//! Execution through the inactive resident accelerator stack. Compiled only with the
//! `legacy-graph` feature: the active database executes every plan on the canonical CPU graph.

use super::*;
use crate::{
    DocumentMap, append_total_order_key,
    execution::{
        RESIDENT_PATTERN_PAIR_MAX_NODE_SLOTS, ResidentBooleanValue, ResidentDeleteFinalRelation,
        ResidentDeleteIntentOrigin, ResidentDeleteOutputSource, ResidentDeleteRequest,
        ResidentDeviceCompletion, ResidentDirection, ResidentEntityBinding, ResidentExecutionId,
        ResidentExecutionObligation, ResidentGraphProcedure, ResidentGraphProcedureRequest,
        ResidentGraphProcedureResult, ResidentMutationIntent, ResidentMutationIntentAction,
        ResidentMutationOperation, ResidentMutationReadDependency, ResidentNodeBinding,
        ResidentNodePipelineRequest, ResidentNodePipelineResult,
        ResidentNullableRelationBindingKind, ResidentNullableRelationOutputColumn,
        ResidentObligationKind, ResidentObligationScope, ResidentOrderColumn,
        ResidentPatternCountRequest, ResidentPatternCountStartLabels,
        ResidentPatternPairPredicateRequest, ResidentPatternPairVisibleNodeScans,
        ResidentPatternPredicateInput, ResidentPatternPredicateRequest,
        ResidentPatternRelationshipTypes, ResidentProcedureTableRequest,
        ResidentQuantifierEntityHandle, ResidentQuantifierEntityList, ResidentQuantifierSource,
        ResidentQuantifierValue, ResidentRowBoundMergeBranch, ResidentRowBoundMergePropertyMode,
        ResidentRowBoundMergePropertySource, ResidentRowBoundRelationshipColumn,
        ResidentRowBoundRelationshipCommand, ResidentRowBoundRelationshipDirection,
        ResidentRowBoundRelationshipOutput, ResidentRowBoundRelationshipStage, ResidentRowColumn,
        ResidentRowCreateCommand, ResidentRowCreateContinuationColumn,
        ResidentRowCreateProjectionSource, ResidentRowMutationIntentAction,
        ResidentRowMutationWorkIntentAction, ResidentSegmentedGraphReadDependency,
        ResidentSegmentedRelation, ResidentSegmentedValueTag, ResidentSortKey, ResidentSortRequest,
        ResidentSortSource, ResidentTemporalArithmeticStatus, ResidentTemporalValue,
        ResidentTemporalValueFunction, ResidentToBooleanRequest, ScratchReservation,
        ValidatedResidentDeleteResult, ValidatedResidentMutationBatch,
        ValidatedResidentRowBoundRelationshipMerge, ValidatedResidentRowCreate,
        ValidatedResidentRowMatchMergeRelationship, resident_row_bound_property_value,
    },
    total_order_key_len,
};
use crate::{
    resident::{
        CompiledResidentBooleanAggregatePlan, CompiledResidentBooleanPlan,
        CompiledResidentCreateNodePlan, CompiledResidentLiteralSortPlan,
        CompiledResidentMutationPlan, CompiledResidentPatternPairPredicateProgram,
        CompiledResidentPlan, CompiledResidentProcedureTablePlan, CompiledResidentRangePlan,
        CompiledResidentRowMutationPlan, CompiledResidentScalarValuePlan,
        CompiledResidentSegmentedAggregationPlan, CompiledResidentTemporalArithmeticPlan,
        CompiledResidentTemporalValuePlan, CompiledResidentToBooleanPlan,
        CompiledResidentValueMatrixPlan, CompiledResidentVectorPlan, ResidentCreateOverlaySource,
        ResidentOutputSource, ResidentValueMatrixOutput, SegmentedContainerKind,
        compile as compile_resident, compile_boolean as compile_resident_boolean,
        compile_boolean_aggregate as compile_resident_boolean_aggregate,
        compile_create_nodes as compile_resident_create_nodes,
        compile_literal_boolean as compile_resident_literal_boolean,
        compile_literal_sort as compile_resident_literal_sort,
        compile_literal_values as compile_resident_literal_values,
        compile_mutation as compile_resident_mutation,
        compile_pattern_pair_predicate_components as compile_resident_pattern_pair_predicate_components,
        compile_pattern_predicate_expression as compile_resident_pattern_predicate_expression,
        compile_procedure_table as compile_resident_procedure_table,
        compile_range as compile_resident_range,
        compile_row_mutation as compile_resident_row_mutation,
        compile_scalar as compile_resident_scalar,
        compile_segmented_aggregation as compile_resident_segmented_aggregation,
        compile_temporal_arithmetic as compile_resident_temporal_arithmetic,
        compile_temporal_values as compile_resident_temporal_values,
        compile_value_matrix as compile_resident_value_matrix,
        compile_vector as compile_resident_vector, decode_resident_scalar_program,
    },
    resident_row::{
        CompiledResidentDeletePlan, CompiledResidentNullableRelationPlan,
        CompiledResidentOutputRender, CompiledResidentQuantifierPlan,
        CompiledResidentRenderedOutput, CompiledResidentRowOutputSource, CompiledResidentRowPlan,
        compile as compile_resident_row, compile_delete as compile_resident_delete,
        compile_direct_node_labels_render as compile_resident_node_labels_render,
        compile_nullable_relation_with_parameters as compile_resident_nullable_relation,
        compile_quantifier as compile_resident_quantifier,
    },
    resident_variable_path::{
        CompiledResidentPatternComprehensionItem, CompiledResidentPatternComprehensionPlan,
        CompiledResidentPatternComprehensionProjection, CompiledResidentVariablePathNodePosition,
        CompiledResidentVariablePathOutput, CompiledResidentVariablePathPlan,
        compile as compile_resident_variable_path,
        compile_pattern_comprehension as compile_resident_pattern_comprehension,
    },
};

pub(super) fn plan_requires_native_resident_execution(plan: &PhysicalPlan) -> bool {
    plan.operators
        .iter()
        .chain(plan.unions.iter().flat_map(|(_, operators)| operators))
        .any(|operator| {
            matches!(
                operator,
                PhysicalOperator::ScanPattern { .. }
                    | PhysicalOperator::CyclicMultiwayJoin { .. }
                    | PhysicalOperator::TemporalHistory(_)
                    | PhysicalOperator::TemporalWindow(_)
                    | PhysicalOperator::TemporalHistoryWindow { .. }
            )
        })
}

/// Write plans may contain a bounded MATCH, but only when every graph access can remain on the
/// resident scan/expand path. The mutation operators themselves still produce the canonical
/// mutation batch; this whitelist prevents unsupported write plans from silently using host graph
/// scans on an active GPU node.
pub(super) fn plan_supports_resident_mutation_execution(plan: &PhysicalPlan) -> bool {
    if !plan.unions.is_empty() {
        return false;
    }
    plan.operators.iter().all(|operator| match operator {
        PhysicalOperator::ScanPattern { pattern, .. } => {
            pattern.variable.is_none()
                && pattern.selector == PathSelector::All
                && pattern.mode == PathMode::DifferentRelationships
                && pattern.steps.len() <= 1
                && pattern.steps.iter().all(|step| {
                    !step.relationship.variable_length
                        && step.relationship.min_hops.is_none()
                        && step.relationship.max_hops.is_none()
                        && step.relationship.properties.is_empty()
                        && step.relationship.direction != Direction::Undirected
                        && step.node.variable.is_some()
                })
        }
        PhysicalOperator::CardinalityCheckpoint { .. }
        | PhysicalOperator::Filter(_)
        | PhysicalOperator::Unwind { .. }
        | PhysicalOperator::Project { .. }
        | PhysicalOperator::CreatePattern(_)
        // `Set` and `Remove` rewrite properties on rows the pattern has already bound. They perform
        // no graph access of their own, so they cannot smuggle in the host scan this whitelist
        // exists to prevent — and leaving them out refused a whole shape of ordinary write. A MATCH
        // filtered by a *parameter* cannot use an equality index at plan time, so it plans as a
        // `ScanPattern` where the identical filter written as a literal plans as a seek; the
        // parameterised form was therefore rejected outright on a GPU node while the literal ran.
        // Every internal writer passes values as parameters (interpolating them would be an
        // injection surface), so this took out property updates across the Workspace layer.
        | PhysicalOperator::Set(_)
        | PhysicalOperator::Remove(_)
        // A plain `DELETE` removes rows the pattern already bound and reads nothing further, so it
        // belongs here for the same reason. `DETACH DELETE` does not: finding a node's incident
        // relationships is graph access, and admitting it here would let it run off a host scan.
        | PhysicalOperator::Delete { detach: false, .. }
        | PhysicalOperator::Limit(_)
        | PhysicalOperator::Finish => true,
        _ => false,
    })
}

/// Decode only the List6 one-hop size scalar and the Pattern2 [6] non-null-list aggregate. In
/// particular, this does not admit a general pattern-comprehension list, an inner predicate,
/// endpoint constraints, or variable-length traversal. The aggregate form additionally requires
/// one named path projected unchanged through one typed outgoing hop.
pub(super) fn resident_pattern_count_expression_shape(
    expression: &Expression,
    outer_variable: &str,
) -> Option<ResidentPatternCountExpressionShape> {
    if let Expression::Function {
        name,
        distinct: false,
        arguments,
    } = expression
        && matches!(name.as_slice(), [name] if name.eq_ignore_ascii_case("count"))
        && let [comprehension] = arguments.as_slice()
        && let Some((pattern, predicate, projection)) = comprehension.pattern_comprehension_parts()
        && let Some(path_variable) = pattern.variable.as_deref()
        && let [step] = pattern.steps.as_slice()
        && predicate.is_none()
        && matches!(projection, Expression::Variable(variable) if variable == path_variable)
        && pattern.selector == PathSelector::All
        && pattern.mode == PathMode::DifferentRelationships
        && pattern.start.variable.as_deref() == Some(outer_variable)
        && pattern.start.labels.is_empty()
        && !pattern.start.property_predicate_present
        && pattern.start.properties.is_empty()
        && step.relationship.variable.is_none()
        && !step.relationship.variable_length
        && step.relationship.min_hops.is_none()
        && step.relationship.max_hops.is_none()
        && step.relationship.types.len() == 1
        && step.relationship.properties.is_empty()
        && step.relationship.direction == Direction::Outgoing
        && step.node.variable.is_none()
        && step.node.labels.is_empty()
        && !step.node.property_predicate_present
        && step.node.properties.is_empty()
    {
        return Some(ResidentPatternCountExpressionShape {
            mode: ResidentPatternCountExpressionMode::NonNullListCount,
            direction: ResidentDirection::Outgoing,
            relationship_type_names: step.relationship.types.clone(),
        });
    }

    let (size_expression, mode) = match expression {
        Expression::Binary {
            left,
            operation: BinaryOperator::Greater,
            right,
        } if matches!(right.as_ref(), Expression::Literal(ScalarValue::Integer(0))) => {
            (left.as_ref(), ResidentPatternCountExpressionMode::Exists)
        }
        _ => (expression, ResidentPatternCountExpressionMode::Count),
    };
    let Expression::Function {
        name,
        distinct: false,
        arguments,
    } = size_expression
    else {
        return None;
    };
    let [function_name] = name.as_slice() else {
        return None;
    };
    let [comprehension] = arguments.as_slice() else {
        return None;
    };
    if !function_name.eq_ignore_ascii_case("size") {
        return None;
    }
    let (pattern, predicate, projection) = comprehension.pattern_comprehension_parts()?;
    let [step] = pattern.steps.as_slice() else {
        return None;
    };
    if predicate.is_some()
        || !matches!(projection, Expression::Literal(ScalarValue::Integer(1)))
        || pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || pattern.start.variable.as_deref() != Some(outer_variable)
        || !pattern.start.labels.is_empty()
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
        || step.relationship.variable.is_some()
        || step.relationship.variable_length
        || step.relationship.min_hops.is_some()
        || step.relationship.max_hops.is_some()
        || !step.relationship.properties.is_empty()
        || step.node.variable.is_some()
        || !step.node.labels.is_empty()
        || step.node.property_predicate_present
        || !step.node.properties.is_empty()
    {
        return None;
    }
    let direction = match step.relationship.direction {
        Direction::Outgoing => ResidentDirection::Outgoing,
        Direction::Incoming => ResidentDirection::Incoming,
        Direction::Undirected => ResidentDirection::Undirected,
    };
    // List6 [7] is the node-plus-existence undirected shape. List6 [8]-[10] are outgoing integer
    // counts. Keeping those two forms distinct prevents this narrow route from becoming a
    // general comparison compiler around pattern comprehensions.
    if (mode == ResidentPatternCountExpressionMode::Exists
        && (direction != ResidentDirection::Undirected || !step.relationship.types.is_empty()))
        || (mode == ResidentPatternCountExpressionMode::Count
            && direction != ResidentDirection::Outgoing)
    {
        return None;
    }
    Some(ResidentPatternCountExpressionShape {
        mode,
        direction,
        relationship_type_names: step.relationship.types.clone(),
    })
}

/// Admit only the complete List6 [7]-[10] or Pattern2 [6] physical pipeline. The labelled scan,
/// one-hop traversal, zero-preserving per-parent aggregation, and final aligned row publication
/// all stay behind one generation-fenced backend call. Pattern2 counts the retained parent rows,
/// because each pattern-comprehension value is a non-null list even when its path count is zero.
pub(super) fn compile_resident_pattern_count_plan(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
) -> Result<Option<CompiledResidentPatternCountPlan>> {
    if !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
    {
        return Ok(None);
    }
    let Some(PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        access,
        ..
    }) = plan.operators.first()
    else {
        return Ok(None);
    };
    let Some(outer_variable) = pattern.start.variable.as_ref() else {
        return Ok(None);
    };
    let [start_label_name] = pattern.start.labels.as_slice() else {
        return Ok(None);
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || pattern.start.property_predicate_present
        || !pattern.start.properties.is_empty()
        || !pattern.steps.is_empty()
        || !matches!(access, ScanAccessPath::Label { label } if label == start_label_name)
    {
        return Ok(None);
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
        return Ok(None);
    };
    cursor += 1;
    if cursor != plan.operators.len() || projection.distinct {
        return Ok(None);
    }

    let (shape, projection) = match projection.items.as_slice() {
        [item] => {
            let Some(shape) =
                resident_pattern_count_expression_shape(&item.expression, outer_variable)
            else {
                return Ok(None);
            };
            let output_name = item.column_name(0);
            let projection = match shape.mode {
                ResidentPatternCountExpressionMode::Count => {
                    ResidentPatternCountProjection::Count { output_name }
                }
                ResidentPatternCountExpressionMode::NonNullListCount => {
                    ResidentPatternCountProjection::NonNullListCount { output_name }
                }
                ResidentPatternCountExpressionMode::Exists => return Ok(None),
            };
            (shape, projection)
        }
        [node_item, boolean_item]
            if matches!(
                &node_item.expression,
                Expression::Variable(variable) if variable == outer_variable
            ) =>
        {
            let Some(shape) =
                resident_pattern_count_expression_shape(&boolean_item.expression, outer_variable)
            else {
                return Ok(None);
            };
            if shape.mode != ResidentPatternCountExpressionMode::Exists {
                return Ok(None);
            }
            (
                shape,
                ResidentPatternCountProjection::ExistsWithNode {
                    node_output_name: node_item.column_name(0),
                    boolean_output_name: boolean_item.column_name(1),
                },
            )
        }
        _ => return Ok(None),
    };

    let node_slots = context.graph.node_slot_count();
    let edge_slots = context.graph.edge_slot_count();
    if node_slots > u32::MAX as usize || edge_slots > u32::MAX as usize {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident pattern count exceeds physical resident-row addressing",
        ));
    }
    let start_labels = context
        .binding_catalog
        .label(start_label_name)
        .map_or(ResidentPatternCountStartLabels::Never, |label| {
            ResidentPatternCountStartLabels::Known(vec![label])
        });
    let relationship_types = if shape.relationship_type_names.is_empty() {
        ResidentPatternRelationshipTypes::Any
    } else {
        let mut known = shape
            .relationship_type_names
            .iter()
            .filter_map(|name| context.binding_catalog.relationship_type(name))
            .collect::<Vec<_>>();
        known.sort_unstable();
        known.dedup();
        if known.is_empty() {
            ResidentPatternRelationshipTypes::Never
        } else {
            ResidentPatternRelationshipTypes::Known(known)
        }
    };
    let execution = fresh_resident_execution_id();
    let request = ResidentPatternCountRequest {
        project: context.project_id,
        expected_bookmark: context.bookmark,
        expected_graph_revision: context.graph.revision(),
        expected_layout_version: context.graph.layout_version(),
        layers: plan.read_layers,
        node_slots,
        edge_slots,
        start_labels,
        direction: shape.direction,
        relationship_types,
        execution,
        scan_obligation: ResidentExecutionObligation {
            id: 1,
            kind: ResidentObligationKind::PatternScan,
            scope: ResidentObligationScope::PatternScan,
        },
        traversal_obligation: ResidentExecutionObligation {
            id: 2,
            kind: ResidentObligationKind::PatternTraversal,
            scope: ResidentObligationScope::PatternLeaf(0),
        },
        final_obligation: ResidentExecutionObligation {
            id: 3,
            kind: ResidentObligationKind::PatternFilter,
            scope: ResidentObligationScope::PatternFinal,
        },
        max_output_rows: if matches!(
            &projection,
            ResidentPatternCountProjection::NonNullListCount { .. }
        ) {
            node_slots
        } else {
            context.max_result_rows.min(node_slots)
        },
    };
    request.validate()?;
    Ok(Some(CompiledResidentPatternCountPlan {
        request,
        outer_variable: outer_variable.clone(),
        projection,
    }))
}

/// Admits only the complete `MATCH (n) WHERE <Pattern1> RETURN n` pipeline. Once this returns a
/// plan, execution owns the whole query and every later failure must propagate rather than fall
/// through to a narrower resident route or the host row executor.
pub(super) fn compile_resident_pattern_predicate_plan(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
) -> Result<Option<CompiledResidentPatternPredicatePlan>> {
    if !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
    {
        return Ok(None);
    }

    let Some(PhysicalOperator::ScanPattern {
        optional: false,
        pattern,
        access: ScanAccessPath::AllNodes,
        ..
    }) = plan.operators.first()
    else {
        return Ok(None);
    };
    let Some(outer_variable) = pattern.start.variable.as_ref() else {
        return Ok(None);
    };
    if pattern.variable.is_some()
        || pattern.selector != PathSelector::All
        || pattern.mode != PathMode::DifferentRelationships
        || !pattern.start.labels.is_empty()
        || !pattern.start.properties.is_empty()
        || !pattern.steps.is_empty()
    {
        return Ok(None);
    }

    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }

    let filter_start = cursor;
    let mut combined_filter = None;
    while let Some(PhysicalOperator::Filter(expression)) = plan.operators.get(cursor) {
        combined_filter = Some(match combined_filter {
            None => expression.clone(),
            Some(left) => Expression::Binary {
                left: Box::new(left),
                operation: BinaryOperator::And,
                right: Box::new(expression.clone()),
            },
        });
        cursor += 1;
    }
    if cursor == filter_start {
        return Ok(None);
    }

    let Some(PhysicalOperator::Project {
        keep_scope: false,
        projection,
    }) = plan.operators.get(cursor)
    else {
        return Ok(None);
    };
    cursor += 1;
    let [item] = projection.items.as_slice() else {
        return Ok(None);
    };
    if projection.distinct
        || !matches!(&item.expression, Expression::Variable(variable) if variable == outer_variable)
        || item
            .alias
            .as_ref()
            .is_some_and(|alias| alias != outer_variable)
        || cursor != plan.operators.len()
    {
        return Ok(None);
    }

    let node_slots = context.graph.node_slot_count();
    if node_slots > u32::MAX as usize {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident Pattern1 visible-node scan exceeds its physical row-address width",
        ));
    }

    let execution = fresh_resident_execution_id();
    let scan_obligation = ResidentExecutionObligation {
        id: 1,
        kind: ResidentObligationKind::PatternScan,
        scope: ResidentObligationScope::PatternScan,
    };
    let Some(compiled) = compile_resident_pattern_predicate_expression(
        combined_filter
            .as_ref()
            .ok_or_else(|| Error::internal("resident Pattern1 filter disappeared"))?,
        outer_variable,
        context.binding_catalog,
        execution,
        2,
    )?
    else {
        return Ok(None);
    };
    if compiled.outer_variable != *outer_variable {
        return Err(Error::internal(
            "resident Pattern1 compiler changed the outer node binding",
        ));
    }

    let request = ResidentPatternPredicateRequest {
        project: context.project_id,
        expected_bookmark: context.bookmark,
        expected_graph_revision: context.graph.revision(),
        expected_layout_version: context.graph.layout_version(),
        layers: plan.read_layers,
        input: ResidentPatternPredicateInput::VisibleNodeScan {
            node_slots,
            obligation: scan_obligation,
        },
        program: compiled.program,
        max_output_rows: context.max_result_rows.min(node_slots),
    };
    request.validate()?;
    Ok(Some(CompiledResidentPatternPredicatePlan {
        request,
        output_name: item.column_name(0),
    }))
}

/// Admits only the complete
/// `MATCH (n), (m) WHERE (n)-[...]->(m) RETURN n, m` pipeline. Both all-node scans and their
/// row-major Cartesian domain remain backend-owned. Physical scan reordering is harmless because
/// both scans have the same visible-node domain; the compiler restores the predicate's semantic
/// start/end orientation before assigning output columns.
pub(super) fn compile_resident_pattern_pair_predicate_plan(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
) -> Result<Option<CompiledResidentPatternPairPredicatePlan>> {
    if !plan.read_only
        || plan.at_time.is_some()
        || !plan.unions.is_empty()
        || !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
    {
        return Ok(None);
    }

    let Some(first_scan) = plan.operators.first() else {
        return Ok(None);
    };
    if !matches!(first_scan, PhysicalOperator::ScanPattern { .. }) {
        return Ok(None);
    }
    let mut cursor = 1_usize;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(second_scan) = plan.operators.get(cursor) else {
        return Ok(None);
    };
    if !matches!(second_scan, PhysicalOperator::ScanPattern { .. }) {
        return Ok(None);
    }
    cursor += 1;
    if matches!(
        plan.operators.get(cursor),
        Some(PhysicalOperator::CardinalityCheckpoint { .. })
    ) {
        cursor += 1;
    }
    let Some(filter) = plan.operators.get(cursor) else {
        return Ok(None);
    };
    if !matches!(filter, PhysicalOperator::Filter(_)) {
        return Ok(None);
    }
    cursor += 1;
    let Some(projection_operator) = plan.operators.get(cursor) else {
        return Ok(None);
    };
    cursor += 1;
    if cursor != plan.operators.len() {
        return Ok(None);
    }

    let execution = fresh_resident_execution_id();
    let compiled = match compile_resident_pattern_pair_predicate_components(
        first_scan,
        second_scan,
        filter,
        projection_operator,
        context.binding_catalog,
        execution,
        1,
    )? {
        Some(compiled) => compiled,
        None => {
            let Some(compiled) = compile_resident_pattern_pair_predicate_components(
                second_scan,
                first_scan,
                filter,
                projection_operator,
                context.binding_catalog,
                execution,
                1,
            )?
            else {
                return Ok(None);
            };
            compiled
        }
    };
    let PhysicalOperator::Project { projection, .. } = projection_operator else {
        return Err(Error::internal(
            "resident paired Pattern1 compiler accepted a non-projecting plan",
        ));
    };
    let [n_item, m_item] = projection.items.as_slice() else {
        return Err(Error::internal(
            "resident paired Pattern1 compiler accepted an invalid projection width",
        ));
    };

    let node_slots = context.graph.node_slot_count();
    if node_slots > RESIDENT_PATTERN_PAIR_MAX_NODE_SLOTS {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident paired Pattern1 visible-node domain exceeds its bounded native frontier",
        ));
    }
    let pair_domain = node_slots.checked_mul(node_slots).ok_or_else(|| {
        Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident paired Pattern1 Cartesian domain overflow",
        )
    })?;
    let CompiledResidentPatternPairPredicateProgram {
        n_variable,
        m_variable,
        n_scan_obligation,
        m_scan_obligation,
        cartesian_obligation,
        program,
    } = compiled;
    let request = ResidentPatternPairPredicateRequest {
        project: context.project_id,
        expected_bookmark: context.bookmark,
        expected_graph_revision: context.graph.revision(),
        expected_layout_version: context.graph.layout_version(),
        layers: plan.read_layers,
        input: ResidentPatternPairVisibleNodeScans {
            node_slots,
            n_obligation: n_scan_obligation,
            m_obligation: m_scan_obligation,
            cartesian_obligation,
        },
        program,
        max_output_pairs: context.max_result_rows.min(pair_domain),
    };
    request.validate()?;
    Ok(Some(CompiledResidentPatternPairPredicatePlan {
        request,
        n_variable,
        m_variable,
        n_output_name: n_item.column_name(0),
        m_output_name: m_item.column_name(1),
    }))
}

pub(super) fn fresh_resident_execution_id() -> ResidentExecutionId {
    let mut random = rand::rng();
    loop {
        let execution = ResidentExecutionId {
            high: random.random(),
            low: random.random(),
        };
        if execution.high != 0 || execution.low != 0 {
            return execution;
        }
    }
}

pub(super) fn render_resident_node_labels(
    value: ResultValue,
    nullable: bool,
) -> Result<ResultValue> {
    match value {
        ResultValue::Node(node) => Ok(ResultValue::List(
            node.labels.into_iter().map(string_value).collect(),
        )),
        ResultValue::Scalar(ScalarValue::Null) if nullable => {
            Ok(ResultValue::Scalar(ScalarValue::Null))
        }
        _ => Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident labels projection did not publish its proven node shape",
        )),
    }
}

pub(super) fn render_resident_non_null_node_path(value: ResultValue) -> Result<ResultValue> {
    match value {
        ResultValue::Node(node) => Ok(ResultValue::Path {
            nodes: vec![node],
            relationships: Vec::new(),
        }),
        _ => Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident node-only path projection did not publish its proven node shape",
        )),
    }
}

pub(super) fn render_resident_node_has_property(
    value: ResultValue,
    key: &str,
) -> Result<ResultValue> {
    match value {
        ResultValue::Node(node) => Ok(ResultValue::Scalar(ScalarValue::Boolean(
            node.properties.contains_key(key),
        ))),
        _ => Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident keys membership projection did not publish its proven node shape",
        )),
    }
}

pub(super) fn render_resident_entity_properties(
    value: ResultValue,
    expect_relationship: bool,
    nullable: bool,
) -> Result<ResultValue> {
    match value {
        ResultValue::Node(node) if !expect_relationship => property_map(&node.properties),
        ResultValue::Relationship(edge) if expect_relationship => property_map(&edge.properties),
        ResultValue::Scalar(ScalarValue::Null) if nullable => {
            Ok(ResultValue::Scalar(ScalarValue::Null))
        }
        _ => Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident properties projection did not publish its proven entity shape",
        )),
    }
}

pub(super) fn resident_render_column_type(render: &CompiledResidentOutputRender) -> ColumnType {
    match render {
        CompiledResidentOutputRender::NonNullNodePath => ColumnType::Path,
        CompiledResidentOutputRender::NonNullNodeLabels
        | CompiledResidentOutputRender::NullableNodeLabels => ColumnType::List,
        CompiledResidentOutputRender::NonNullNodeHasProperty { .. } => ColumnType::Boolean,
        CompiledResidentOutputRender::NonNullNodeProperties
        | CompiledResidentOutputRender::NullableNodeProperties
        | CompiledResidentOutputRender::NonNullRelationshipProperties
        | CompiledResidentOutputRender::NullableRelationshipProperties => ColumnType::Map,
    }
}

pub(super) fn render_resident_value(
    value: ResultValue,
    render: &CompiledResidentOutputRender,
) -> Result<ResultValue> {
    match render {
        CompiledResidentOutputRender::NonNullNodePath => render_resident_non_null_node_path(value),
        CompiledResidentOutputRender::NonNullNodeLabels => {
            render_resident_node_labels(value, false)
        }
        CompiledResidentOutputRender::NullableNodeLabels => {
            render_resident_node_labels(value, true)
        }
        CompiledResidentOutputRender::NonNullNodeHasProperty { key } => {
            render_resident_node_has_property(value, key)
        }
        CompiledResidentOutputRender::NonNullNodeProperties => {
            render_resident_entity_properties(value, false, false)
        }
        CompiledResidentOutputRender::NullableNodeProperties => {
            render_resident_entity_properties(value, false, true)
        }
        CompiledResidentOutputRender::NonNullRelationshipProperties => {
            render_resident_entity_properties(value, true, false)
        }
        CompiledResidentOutputRender::NullableRelationshipProperties => {
            render_resident_entity_properties(value, true, true)
        }
    }
}

pub(super) fn render_resident_output_schema(
    schema: &mut [(String, ColumnType)],
    output: &CompiledResidentRenderedOutput,
) -> Result<()> {
    let Some((name, value_type)) = schema.get_mut(output.index) else {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident rendered projection omitted its output schema",
        ));
    };
    if name != &output.name {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident rendered projection changed its output name",
        ));
    }
    if *value_type != ColumnType::Null {
        *value_type = resident_render_column_type(&output.render);
    }
    Ok(())
}

pub(super) fn render_resident_output_batch(
    batch: &mut ResultBatch,
    output: &CompiledResidentRenderedOutput,
) -> Result<()> {
    if !batch.validate() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident rendered projection received a malformed result batch",
        ));
    }
    let Some(column) = batch.columns.get_mut(output.index) else {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident rendered projection omitted its output column",
        ));
    };
    if column.name != output.name {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident rendered projection changed its output column name",
        ));
    }
    column.values = std::mem::take(&mut column.values)
        .into_iter()
        .map(|value| render_resident_value(value, &output.render))
        .collect::<Result<Vec<_>>>()?;
    if column.value_type != ColumnType::Null {
        column.value_type = resident_render_column_type(&output.render);
    }
    Ok(())
}

pub(super) fn render_resident_stream_item(
    item: &mut ExecutionStreamItem,
    outputs: &[CompiledResidentRenderedOutput],
) -> Result<()> {
    match item {
        ExecutionStreamItem::Schema(schema) => {
            for output in outputs {
                render_resident_output_schema(schema, output)?;
            }
        }
        ExecutionStreamItem::Batch(batch) => {
            for output in outputs {
                render_resident_output_batch(batch, output)?;
            }
        }
    }
    Ok(())
}

pub(super) fn render_resident_execution_output(
    output: &mut ExecutionOutput,
    renders: &[CompiledResidentRenderedOutput],
) -> Result<()> {
    for render in renders {
        render_resident_output_schema(&mut output.result.schema, render)?;
        for batch in &mut output.result.batches {
            render_resident_output_batch(batch, render)?;
        }
    }
    Ok(())
}

pub(super) fn execute_resident_plan(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    // The canonical database runs without a resident backend. Decline before any resident
    // compilation, which would otherwise rewrite and clone the plan only to be discarded.
    if context.backend.is_none() {
        return Ok(None);
    }
    let Some(rendered) = compile_resident_node_labels_render(plan, context.binding_catalog) else {
        return execute_resident_plan_unrendered(plan, context, procedures, stream);
    };

    if let Some(emit) = stream.as_deref_mut() {
        let mut render_and_emit = |mut item: ExecutionStreamItem| {
            render_resident_stream_item(&mut item, &rendered.outputs)?;
            emit(item)
        };
        let mut rendered_stream: Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>> =
            Some(&mut render_and_emit);
        let Some(mut output) = execute_resident_plan_unrendered(
            &rendered.plan,
            context,
            procedures,
            &mut rendered_stream,
        )?
        else {
            return Ok(None);
        };
        render_resident_execution_output(&mut output, &rendered.outputs)?;
        return Ok(Some(output));
    }

    let mut no_stream = None;
    let Some(mut output) =
        execute_resident_plan_unrendered(&rendered.plan, context, procedures, &mut no_stream)?
    else {
        return Ok(None);
    };
    render_resident_execution_output(&mut output, &rendered.outputs)?;
    Ok(Some(output))
}

/// Attempts the resident *grouping* aggregation path (the one `stdev`/`variance` already take) for a
/// plan the segmented-aggregation compiler would otherwise claim. Both are correct, but they scale
/// very differently: this path reduces a resident property column in place through
/// `execute_node_group_pipeline`, whereas the segmented compiler materializes a per-row cell matrix
/// and reduces that — ~30x slower at millions of rows. Routing `sum`/`avg`/`min`/`max`/`count` and
/// single-key group-bys here, ahead of the segmented dispatch, closes that gap while leaving every
/// shape this compiler declines (containers, distinct segmented kernels, non-integer keys) to the
/// segmented path untouched.
///
/// Returns `Ok(None)` — deferring to the segmented dispatch and the rest of the chain — whenever the
/// grouping compiler declines the plan, the plan is not an aggregation, or a projected column is not
/// a resident integer column. The gate mirrors the segmented dispatch's own residency preconditions.
pub(super) fn try_execute_resident_grouping_aggregation(
    plan: &PhysicalPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    if !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        || backend.resident_bookmark(context.project_id) != Some(context.bookmark)
        || backend.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Ok(None);
    }
    let Some(mut compiled) = compile_resident(
        plan,
        context.project_id,
        context.binding_catalog,
        context.graph,
        context.temporal,
        &context.parameters,
        context.bookmark.index,
        context.max_result_rows,
    )?
    else {
        return Ok(None);
    };
    // Only intercept aggregations. Plain reads, expansions and temporal plans stay on the main
    // dispatch chain, which reaches the identical `compile_resident` call at its tail.
    if compiled.grouping.is_none() || compiled.temporal.is_some() {
        return Ok(None);
    }
    preserve_resident_repeated_endpoint_equality(plan, &mut compiled.request);
    // The resident group pipeline consumes integer columns; any non-integer projected property means
    // this fast path cannot answer the plan, so defer to the segmented path (identical check to the
    // tail `compile_resident` dispatch below).
    if compiled
        .request
        .predicates
        .iter()
        .any(|predicate| !context.graph.node_property_is_integer(predicate.property))
        || compiled
            .request
            .expansion
            .as_ref()
            .is_some_and(|expansion| {
                expansion
                    .end_predicates
                    .iter()
                    .any(|predicate| !context.graph.node_property_is_integer(predicate.property))
            })
        || compiled.request.orders.iter().any(|order| {
            !context.graph.node_property_is_integer(order.property)
                && !context.graph.node_property_is_boolean(order.property)
                && !context.graph.node_property_is_float(order.property)
                && !context.graph.node_property_is_string(order.property)
        })
        || compiled
            .grouping
            .iter()
            .chain(&compiled.additional_groupings)
            .any(|grouping| {
                grouping
                    .key
                    .into_iter()
                    .chain(grouping.value)
                    .any(|projection| !context.graph.node_property_is_integer(projection.property))
            })
        || compiled
            .request
            .property_null_projections
            .iter()
            .any(|projection| {
                projection
                    .property
                    .is_some_and(|property| !context.graph.node_property_is_integer(property))
            })
    {
        return Ok(None);
    }
    for output in &mut compiled.outputs {
        if let ResidentOutputSource::Integer(binding, property) = output.source
            && !context.graph.node_property_is_integer(property)
        {
            output.source = ResidentOutputSource::Property(binding, property);
        }
    }
    compiled
        .request
        .integer_projections
        .retain(|projection| context.graph.node_property_is_integer(projection.property));
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident node pipeline backend does not own the requested canonical snapshot",
        ));
    }
    check_execution(context)?;
    execute_resident_group_plan(plan, &compiled, pinned.as_ref(), context, stream).map(Some)
}

pub(super) fn execute_resident_plan_unrendered(
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    procedures: Option<&ProcedureCatalog>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<Option<ExecutionOutput>> {
    let Some(backend) = context.backend else {
        return Ok(None);
    };
    // A plan that reads a declared temporal property, without itself being a temporal plan, must
    // stay on the host path: see `plan_reads_declared_temporal_property`. Plans that carry their
    // own time — a query-level `AT TIME`, or a `HISTORY`/`WINDOW` operator — already resolve the
    // series through compilers that know about it, and are left accelerated.
    if plan_temporal_mode(plan) == 0 && plan_reads_declared_temporal_property(plan, context) {
        return Ok(None);
    }
    // Complete path and segmented programs can seal multiple aggregation stages. Give both
    // compilers their generation-pinned admission opportunity before declining the plan; narrower
    // single-stage routes must not consume only a prefix of a multistage aggregation.
    if backend.kind() != crate::execution::BackendKind::Cpu
        && aggregating_projection_count(plan) > 1
    {
        if context.prior_graph_mutations.is_empty()
            && context.prior_temporal_mutations.is_empty()
            && backend.resident_bookmark(context.project_id) == Some(context.bookmark)
            && backend.resident_graph_revision(context.project_id) == Some(context.graph.revision())
            && backend.supports_native_variable_path()
            && let Some(compiled) = compile_resident_variable_path(
                plan,
                context.project_id,
                context.bookmark,
                context.binding_catalog,
                context.graph,
                context.max_result_rows,
            )?
        {
            return execute_resident_variable_path_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
        if context.prior_graph_mutations.is_empty()
            && context.prior_temporal_mutations.is_empty()
            && backend.resident_bookmark(context.project_id) == Some(context.bookmark)
            && backend.resident_graph_revision(context.project_id) == Some(context.graph.revision())
            && resident_catalog_matches_canonical(context)
            && backend.supports_native_segmented_aggregation()
            && let Some(compiled) = compile_resident_segmented_aggregation(
                plan,
                context.project_id,
                context.graph,
                &context.parameters,
                context.bookmark,
                fresh_resident_execution_id(),
                context.max_result_rows,
            )?
        {
            return execute_resident_segmented_aggregation_plan(
                plan, &compiled, backend, context, stream,
            )
            .map(Some);
        }
        return Ok(None);
    }
    if let Some(compiled) = compile_resident_pattern_count_plan(plan, context)? {
        return execute_resident_pattern_count_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && backend.supports_native_variable_path()
        && let Some(compiled) = compile_resident_pattern_comprehension(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
        )?
    {
        return execute_resident_pattern_comprehension_plan(
            plan, &compiled, backend, context, stream,
        )
        .map(Some);
    }
    // Pattern comprehensions are currently a CPU-reference expression. Do not allow a narrower
    // resident compiler to consume any shape outside the sealed compiler above and accidentally
    // claim that host-side correlated traversal or list construction was native GPU execution.
    if backend.kind() != crate::execution::BackendKind::Cpu
        && plan_contains_pattern_comprehension(plan)
    {
        return Ok(None);
    }
    if let Some(procedures) = procedures
        && let Some(compiled) =
            compile_resident_procedure_table(plan, procedures, &context.parameters)?
    {
        return execute_resident_procedure_table_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if let Some(procedures) = procedures
        && let Some(erased) = erase_in_query_unit_procedure(plan, procedures, &context.parameters)?
    {
        // Recursion is bounded: the only procedure operator was removed, and no host procedure
        // execution is involved. The unchanged plan metadata still binds the resident read to the
        // same canonical graph snapshot and dependencies.
        return execute_resident_plan(&erased, context, None, stream);
    }
    // Execution-scoped relation procedures need their own native constant-table operator. Until
    // that exists, strict GPU execution must reject the complete plan instead of running CALL on
    // the host after a partially resident prefix.
    if procedures.is_some()
        && plan
            .operators
            .iter()
            .chain(plan.unions.iter().flat_map(|(_, branch)| branch))
            .any(|operator| matches!(operator, PhysicalOperator::BuiltinProcedure(_)))
    {
        return Ok(None);
    }
    if !plan.read_only {
        if !context.prior_graph_mutations.is_empty()
            || !context.prior_temporal_mutations.is_empty()
            || backend.resident_bookmark(context.project_id) != Some(context.bookmark)
            || backend.resident_graph_revision(context.project_id) != Some(context.graph.revision())
            || !resident_catalog_matches_canonical(context)
        {
            return Ok(None);
        }
        let mut random = rand::rng();
        let execution = loop {
            let execution = ResidentExecutionId {
                high: random.random(),
                low: random.random(),
            };
            if execution.high != 0 || execution.low != 0 {
                break execution;
            }
        };
        if let Some(compiled) = compile_resident_row_mutation(
            plan,
            context.project_id,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            context.bookmark,
            execution,
            context.next_node_id,
            context.next_edge_id,
            context.max_result_rows,
        )? {
            return execute_resident_row_mutation_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
        if backend.supports_native_create_node()
            && let Some(compiled) = compile_resident_create_nodes(
                plan,
                context.project_id,
                context.graph,
                &context.parameters,
                context.bookmark,
                execution,
                context.next_node_id,
            )?
        {
            return execute_resident_create_node_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
        if let Some(compiled) = compile_resident_delete(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            execution,
            context.max_result_rows,
        )? {
            return execute_resident_delete_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
        let Some(compiled) = compile_resident_mutation(
            plan,
            context.project_id,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            context.bookmark,
            execution,
            context.max_result_rows,
        )?
        else {
            return Ok(None);
        };
        return execute_resident_mutation_plan(plan, &compiled, backend, context, stream).map(Some);
    }
    if let Some(compiled) = compile_resident_pattern_pair_predicate_plan(plan, context)? {
        return execute_resident_pattern_pair_predicate_plan(
            plan, &compiled, backend, context, stream,
        )
        .map(Some);
    }
    if let Some(compiled) = compile_resident_pattern_predicate_plan(plan, context)? {
        return execute_resident_pattern_predicate_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if backend.supports_native_quantifier_program()
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && backend.resident_bookmark(context.project_id) == Some(context.bookmark)
        && backend.resident_graph_revision(context.project_id) == Some(context.graph.revision())
        && resident_catalog_matches_canonical(context)
        && let Some(compiled) = compile_resident_quantifier(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            context.max_result_rows,
        )?
    {
        return execute_resident_quantifier_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    // Prefer the resident grouping pipeline (in-place column reduction) over the segmented
    // aggregation compiler (per-row cell materialization) for the aggregation shapes it accepts.
    if let Some(output) = try_execute_resident_grouping_aggregation(plan, backend, context, stream)?
    {
        return Ok(Some(output));
    }
    if backend.supports_native_segmented_aggregation()
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && backend.resident_bookmark(context.project_id) == Some(context.bookmark)
        && backend.resident_graph_revision(context.project_id) == Some(context.graph.revision())
        && resident_catalog_matches_canonical(context)
    {
        let execution = fresh_resident_execution_id();
        if let Some(compiled) = compile_resident_segmented_aggregation(
            plan,
            context.project_id,
            context.graph,
            &context.parameters,
            context.bookmark,
            execution,
            context.max_result_rows,
        )? {
            return execute_resident_segmented_aggregation_plan(
                plan, &compiled, backend, context, stream,
            )
            .map(Some);
        }
    }
    if let Some(compiled) =
        compile_resident_literal_sort(plan, &context.parameters, context.max_result_rows)?
    {
        return execute_resident_literal_sort_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if backend.supports_native_range_program() {
        if let Some(compiled) =
            compile_resident_range(plan, &context.parameters, context.max_result_rows)?
        {
            return execute_resident_range_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
    }
    if backend.supports_native_temporal_arithmetic_program()
        && context.prior_graph_mutations.is_empty()
        && context.prior_temporal_mutations.is_empty()
        && backend.resident_bookmark(context.project_id) == Some(context.bookmark)
        && backend.resident_graph_revision(context.project_id) == Some(context.graph.revision())
        && resident_catalog_matches_canonical(context)
    {
        let execution = fresh_resident_execution_id();
        if let Some(compiled) = compile_resident_temporal_arithmetic(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            execution,
            context.max_result_rows,
        )? {
            return execute_resident_temporal_arithmetic_plan(
                plan, &compiled, backend, context, stream,
            )
            .map(Some);
        }
    }
    if backend.supports_native_temporal_value_program() {
        if let Some(compiled) = compile_resident_temporal_values(plan, &context.parameters)? {
            return execute_resident_temporal_value_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
    }
    if backend.supports_native_scalar_program() {
        if let Some(compiled) = compile_resident_literal_values(plan, &context.parameters)? {
            return execute_resident_scalar_value_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
    }
    if backend.supports_native_boolean_aggregate_program() {
        if let Some(compiled) =
            compile_resident_boolean_aggregate(plan, &context.parameters, context.max_result_rows)?
        {
            return execute_resident_boolean_aggregate_plan(
                plan, &compiled, backend, context, stream,
            )
            .map(Some);
        }
    }
    if backend.supports_native_boolean_program() {
        if let Some(compiled) =
            compile_resident_boolean(plan, &context.parameters, context.max_result_rows)?
        {
            return execute_resident_boolean_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
        if let Some(compiled) = compile_resident_literal_boolean(plan, &context.parameters)? {
            return execute_resident_boolean_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
    }
    if backend.supports_native_to_boolean() {
        if let Some(compiled) =
            compile_resident_scalar(plan, &context.parameters, context.max_result_rows)?
        {
            return execute_resident_to_boolean_plan(plan, &compiled, backend, context, stream)
                .map(Some);
        }
    }
    if !context.prior_graph_mutations.is_empty()
        || !context.prior_temporal_mutations.is_empty()
        || backend.resident_bookmark(context.project_id) != Some(context.bookmark)
        || backend.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Ok(None);
    }
    // A plain fixed one-hop read streams through the resident scan/expand executors in O(limit), so
    // prefer that path when its compiler accepts the plan — routing a streamable read to the
    // variable-path trail command (or the nullable-relation candidate buffer) would be
    // O(edges × frontier) and unable to scale. But the streaming compiler declines filters it cannot
    // lower (relationship-property predicates, string comparisons): those must still execute natively
    // on the richer compilers below rather than fall back to host. So the streaming attempt comes
    // first, and the variable-path / nullable-relation compilers are the fallback for everything it
    // declines — no longer gated off for every plain read.
    let plain_streamable_read = plan_is_plain_streamable_read(plan);
    if plain_streamable_read
        && let Some(compiled) = compile_resident_row(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            context.max_result_rows,
        )?
    {
        return execute_resident_row_plan(plan, &compiled, backend, context, stream).map(Some);
    }
    if backend.supports_native_variable_path()
        && let Some(compiled) = compile_resident_variable_path(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            context.max_result_rows,
        )?
    {
        return execute_resident_variable_path_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if let Some(compiled) = compile_resident_nullable_relation(
        plan,
        context.project_id,
        context.bookmark,
        context.binding_catalog,
        context.graph,
        &context.parameters,
        context.max_result_rows,
    )? {
        let predicates_supported = compiled.request.predicate_program.is_empty()
            || backend.supports_nullable_relation_predicates();
        let scope_limit_supported = !compiled.request.program.requires_stable_scope_limit()?
            || backend.supports_nullable_relation_scope_limit();
        let existing_relationship_supported =
            !compiled.request.program.requires_existing_relationship()?
                || backend.supports_nullable_relation_existing_relationship();
        let relationship_endpoint_seed_supported = !compiled
            .request
            .predicate_program
            .requires_relationship_endpoint_seed()
            || backend.supports_nullable_relation_relationship_endpoint_seed();
        let string_property_equality_supported = !compiled
            .request
            .predicate_program
            .requires_string_property_equality()
            || backend.supports_nullable_relation_string_property_equality();
        if predicates_supported
            && scope_limit_supported
            && existing_relationship_supported
            && relationship_endpoint_seed_supported
            && string_property_equality_supported
        {
            return execute_resident_nullable_relation_plan(
                plan, &compiled, backend, context, stream,
            )
            .map(Some);
        }
    }
    // Non-plain reads reach the streaming compiler here (plain reads already tried it first, above).
    if !plain_streamable_read
        && let Some(compiled) = compile_resident_row(
            plan,
            context.project_id,
            context.bookmark,
            context.binding_catalog,
            context.graph,
            &context.parameters,
            context.max_result_rows,
        )?
    {
        return execute_resident_row_plan(plan, &compiled, backend, context, stream).map(Some);
    }
    if let Some(compiled) = compile_resident_value_matrix(
        plan,
        context.project_id,
        context.binding_catalog,
        &context.parameters,
        context.max_result_rows,
    )? {
        return execute_resident_value_matrix_plan(plan, &compiled, backend, context, stream)
            .map(Some);
    }
    if let Some(compiled) = compile_resident_vector(
        plan,
        context.project_id,
        context.binding_catalog,
        &context.parameters,
    )? && context
        .vector_indexes
        .get(&compiled.search.index)
        .is_none_or(|source| !source.exact.has_multi_span_owners())
    {
        return execute_resident_vector_plan(plan, &compiled, context, stream).map(Some);
    }
    let Some(mut compiled) = compile_resident(
        plan,
        context.project_id,
        context.binding_catalog,
        context.graph,
        context.temporal,
        &context.parameters,
        context.bookmark.index,
        context.max_result_rows,
    )?
    else {
        return Ok(None);
    };
    preserve_resident_repeated_endpoint_equality(plan, &mut compiled.request);
    if compiled
        .request
        .predicates
        .iter()
        .any(|predicate| !context.graph.node_property_is_integer(predicate.property))
        || compiled
            .request
            .expansion
            .as_ref()
            .is_some_and(|expansion| {
                expansion
                    .end_predicates
                    .iter()
                    .any(|predicate| !context.graph.node_property_is_integer(predicate.property))
            })
        || compiled.request.orders.iter().any(|order| {
            !context.graph.node_property_is_integer(order.property)
                && !context.graph.node_property_is_boolean(order.property)
                && !context.graph.node_property_is_float(order.property)
                && !context.graph.node_property_is_string(order.property)
        })
        || compiled
            .grouping
            .iter()
            .chain(&compiled.additional_groupings)
            .any(|grouping| {
                grouping
                    .key
                    .into_iter()
                    .chain(grouping.value)
                    .any(|projection| !context.graph.node_property_is_integer(projection.property))
            })
        || compiled
            .request
            .property_null_projections
            .iter()
            .any(|projection| {
                projection
                    .property
                    .is_some_and(|property| !context.graph.node_property_is_integer(property))
            })
    {
        return Ok(None);
    }
    for output in &mut compiled.outputs {
        if let ResidentOutputSource::Integer(binding, property) = output.source
            && !context.graph.node_property_is_integer(property)
        {
            output.source = ResidentOutputSource::Property(binding, property);
        }
    }
    compiled
        .request
        .integer_projections
        .retain(|projection| context.graph.node_property_is_integer(projection.property));
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident node pipeline backend does not own the requested canonical snapshot",
        ));
    }
    check_execution(context)?;
    if compiled.grouping.is_some() {
        return execute_resident_group_plan(plan, &compiled, pinned.as_ref(), context, stream)
            .map(Some);
    }
    if compiled.temporal.is_some() {
        return execute_resident_temporal_plan(plan, &compiled, pinned.as_ref(), context, stream)
            .map(Some);
    }
    let resident = pinned.execute_node_pipeline(&compiled.request, &context.cancellation)?;
    if resident.start_rows.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "query row budget exceeded",
        ));
    }
    let row_count = resident.start_rows.len();
    let expansion_count = compiled.request.expansion_steps().count();
    let relationship_count = compiled.request.relationship_column_count();
    let node_columns_valid = if expansion_count == 0 {
        resident.end_rows.is_empty() && resident.intermediate_node_rows.is_empty()
    } else {
        resident.end_rows.len() == row_count
            && resident.intermediate_node_rows.len() == expansion_count - 1
            && resident
                .intermediate_node_rows
                .iter()
                .all(|column| column.len() == row_count)
    };
    let relationship_columns_valid = if relationship_count == 0 {
        resident.edge_rows.is_empty() && resident.intermediate_edge_rows.is_empty()
    } else {
        resident.edge_rows.len() == row_count
            && resident.intermediate_edge_rows.len() == relationship_count - 1
            && resident
                .intermediate_edge_rows
                .iter()
                .all(|column| column.len() == row_count)
    };
    if resident.integer_columns.iter().any(|column| {
        column.values.len() != resident.start_rows.len()
            || column.validity.len() != resident.start_rows.len()
    }) || resident.boolean_columns.iter().any(|column| {
        column.values.len() != resident.start_rows.len()
            || column.values.iter().any(|value| *value > 1)
    }) || !node_columns_valid
        || !relationship_columns_valid
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident node pipeline returned columns with different lengths",
        ));
    }
    let graph = GraphReadView::new(context.graph);
    let mut columns = Vec::with_capacity(compiled.outputs.len());
    for output in &compiled.outputs {
        let (value_type, values) = match output.source {
            ResidentOutputSource::Node(binding) => {
                let rows = resident_node_rows(&resident, binding)?;
                let values = rows
                    .iter()
                    .map(|dense| {
                        if *dense == crate::execution::RESIDENT_NULL_ROW {
                            Ok(ResultValue::Scalar(ScalarValue::Null))
                        } else {
                            materialize_node(&graph, *dense).map(ResultValue::Node)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let value_type = if values
                    .iter()
                    .any(|value| matches!(value, ResultValue::Node(_)))
                {
                    ColumnType::Node
                } else {
                    ColumnType::Null
                };
                (value_type, values)
            }
            ResidentOutputSource::Relationship => {
                let values = resident
                    .edge_rows
                    .iter()
                    .map(|dense| {
                        if *dense == crate::execution::RESIDENT_NULL_ROW {
                            Ok(ResultValue::Scalar(ScalarValue::Null))
                        } else {
                            materialize_edge(&graph, *dense).map(ResultValue::Relationship)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let value_type = if values
                    .iter()
                    .any(|value| matches!(value, ResultValue::Relationship(_)))
                {
                    ColumnType::Relationship
                } else {
                    ColumnType::Null
                };
                (value_type, values)
            }
            ResidentOutputSource::Integer(binding, property) => {
                let column = resident
                    .integer_columns
                    .iter()
                    .find(|column| column.binding == binding && column.property == property)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident node pipeline omitted a projected column",
                        )
                    })?;
                let values = column
                    .values
                    .iter()
                    .zip(&column.validity)
                    .map(|(value, valid)| {
                        ResultValue::Scalar(if *valid == 0 {
                            ScalarValue::Null
                        } else {
                            ScalarValue::Integer(*value)
                        })
                    })
                    .collect::<Vec<_>>();
                let value_type = if column.validity.iter().any(|valid| *valid != 0) {
                    ColumnType::Integer
                } else {
                    ColumnType::Null
                };
                (value_type, values)
            }
            ResidentOutputSource::Property(binding, property) => {
                let rows = resident_node_rows(&resident, binding)?;
                let values = rows
                    .iter()
                    .map(|dense| {
                        if *dense == crate::execution::RESIDENT_NULL_ROW {
                            return Ok(ResultValue::Scalar(ScalarValue::Null));
                        }
                        graph
                            .node_dense(*dense)
                            .and_then(|node| node.property(property))
                            .map_or(
                                Ok(ResultValue::Scalar(ScalarValue::Null)),
                                ResultValue::from_property,
                            )
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut value_type = ColumnType::Null;
                for value in &values {
                    let next = value.column_type();
                    if next == ColumnType::Null {
                        continue;
                    }
                    if value_type == ColumnType::Null {
                        value_type = next;
                    } else if value_type != next {
                        value_type = ColumnType::Any;
                        break;
                    }
                }
                (value_type, values)
            }
            ResidentOutputSource::PropertyIsNull(projection) => {
                let column = resident
                    .boolean_columns
                    .iter()
                    .find(|column| column.projection == projection)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident node pipeline omitted a Boolean property-null projection",
                        )
                    })?;
                let values = column
                    .values
                    .iter()
                    .map(|value| ResultValue::Scalar(ScalarValue::Boolean(*value != 0)))
                    .collect::<Vec<_>>();
                (ColumnType::Boolean, values)
            }
            ResidentOutputSource::GroupKey | ResidentOutputSource::GroupAggregate(_) => {
                return Err(Error::internal(
                    "resident grouping output reached the row pipeline",
                ));
            }
            ResidentOutputSource::TemporalSample
            | ResidentOutputSource::TemporalTime
            | ResidentOutputSource::TemporalValue
            | ResidentOutputSource::TemporalBucket
            | ResidentOutputSource::TemporalBucketStart
            | ResidentOutputSource::TemporalBucketEnd => {
                return Err(Error::internal(
                    "resident temporal output reached the row pipeline",
                ));
            }
        };
        columns.push(ResultColumn {
            name: output.name.clone(),
            value_type,
            values,
        });
    }
    let schema = columns
        .iter()
        .map(|column| (column.name.clone(), column.value_type.clone()))
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..resident.start_rows.len()).step_by(batch_rows) {
        check_execution(context)?;
        let end = start
            .saturating_add(batch_rows)
            .min(resident.start_rows.len());
        let batch = ResultBatch {
            row_count: end - start,
            columns: columns
                .iter()
                .map(|column| ResultColumn {
                    name: column.name.clone(),
                    value_type: column.value_type.clone(),
                    values: column.values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    let mut dependent_node_rows = BTreeSet::new();
    for dense in resident
        .start_rows
        .iter()
        .chain(&resident.end_rows)
        .chain(resident.intermediate_node_rows.iter().flatten())
    {
        if *dense == crate::execution::RESIDENT_NULL_ROW || !dependent_node_rows.insert(*dense) {
            continue;
        }
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident node pipeline selected a deleted node",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
    }
    let mut dependent_edge_rows = BTreeSet::new();
    for dense in resident
        .edge_rows
        .iter()
        .chain(resident.intermediate_edge_rows.iter().flatten())
    {
        if *dense == crate::execution::RESIDENT_NULL_ROW || !dependent_edge_rows.insert(*dense) {
            continue;
        }
        let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident node pipeline selected a deleted relationship",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Relationship(edge.id()), edge.revision());
    }
    Ok(Some(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    }))
}

/// The general resident compiler represents an OPTIONAL single-hop expansion following a
/// node-only scan as the request's first expansion. Preserve a repeated endpoint variable as an
/// equality constraint at that boundary: `(a)-[r]-(a)` may select parallel self-loops, but never
/// an ordinary edge which merely touches `a`.
pub(super) fn preserve_resident_repeated_endpoint_equality(
    plan: &PhysicalPlan,
    request: &mut ResidentNodePipelineRequest,
) {
    let repeated_optional_endpoint = plan.operators.iter().any(|operator| {
        let PhysicalOperator::ScanPattern {
            optional: true,
            pattern,
            ..
        } = operator
        else {
            return false;
        };
        let [step] = pattern.steps.as_slice() else {
            return false;
        };
        pattern.start.variable.is_some()
            && pattern.start.variable.as_ref() == step.node.variable.as_ref()
    });
    if repeated_optional_endpoint
        && let Some(expansion) = &mut request.expansion
        && expansion.optional
    {
        expansion.end_equals_start = true;
    }
}

pub(super) fn resident_catalog_matches_canonical(context: &ExecutionContext<'_>) -> bool {
    let binding = context.binding_catalog;
    let canonical = context.graph.catalog();
    binding.optimizer_generation() == canonical.optimizer_generation()
        && binding.next_label_id() == canonical.next_label_id()
        && binding.next_property_id() == canonical.next_property_id()
        && binding.next_relationship_type_id() == canonical.next_relationship_type_id()
}

pub(super) fn execute_resident_pattern_count_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPatternCountPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let request = &compiled.request;
    if !resident_catalog_matches_canonical(context)
        || request.project != context.project_id
        || request.expected_bookmark != context.bookmark
        || request.expected_graph_revision != context.graph.revision()
        || request.expected_layout_version != context.graph.layout_version()
        || request.layers != plan.read_layers
        || request.node_slots != context.graph.node_slot_count()
        || request.edge_slots != context.graph.edge_slot_count()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident pattern-count compiler generation no longer matches the canonical statement",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident pattern-count backend does not own the requested canonical snapshot",
        ));
    }
    check_execution(context)?;
    let raw = pinned.execute_pattern_count(request, &context.cancellation)?;
    let validated = raw.validate(request, pinned.kind())?;
    check_execution(context)?;
    let (rows, counts) = validated.into_columns();

    let graph = GraphReadView::new(context.graph);
    let include_nodes = matches!(
        &compiled.projection,
        ResidentPatternCountProjection::ExistsWithNode { .. }
    );
    let mut node_values = include_nodes.then(|| Vec::with_capacity(rows.len()));
    let mut scalar_values = Vec::with_capacity(rows.len());
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for (index, (dense, count)) in rows.iter().zip(&counts).enumerate() {
        if index.is_multiple_of(4096) {
            check_execution(context)?;
        }
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                format!(
                    "resident pattern count selected a missing or deleted `{}` node",
                    compiled.outer_variable
                ),
            )
        })?;
        if !plan.read_layers.contains_layer(node.layer())
            || match &request.start_labels {
                ResidentPatternCountStartLabels::Known(labels) => {
                    labels.iter().any(|label| !node.labels().contains(label))
                }
                ResidentPatternCountStartLabels::Never => true,
            }
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident pattern count selected a node outside its labelled visible domain",
            ));
        }
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
        if let Some(node_values) = &mut node_values {
            node_values.push(ResultValue::Node(materialize_node(&graph, *dense)?));
        }
        match &compiled.projection {
            ResidentPatternCountProjection::Count { .. } => {
                scalar_values.push(ResultValue::Scalar(ScalarValue::Integer(i64::from(*count))))
            }
            ResidentPatternCountProjection::ExistsWithNode { .. } => {
                scalar_values.push(ResultValue::Scalar(ScalarValue::Boolean(*count > 0)))
            }
            ResidentPatternCountProjection::NonNullListCount { .. } => {}
        }
    }
    if matches!(
        &compiled.projection,
        ResidentPatternCountProjection::NonNullListCount { .. }
    ) {
        scalar_values.push(ResultValue::Scalar(ScalarValue::Integer(
            i64::try_from(rows.len()).map_err(|_| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "resident pattern list cardinality exceeds INTEGER",
                )
            })?,
        )));
    }

    let (schema, columns, output_row_count) = match &compiled.projection {
        ResidentPatternCountProjection::Count { output_name } => (
            vec![(output_name.clone(), ColumnType::Integer)],
            vec![(output_name.clone(), ColumnType::Integer, scalar_values)],
            rows.len(),
        ),
        ResidentPatternCountProjection::NonNullListCount { output_name } => (
            vec![(output_name.clone(), ColumnType::Integer)],
            vec![(output_name.clone(), ColumnType::Integer, scalar_values)],
            1,
        ),
        ResidentPatternCountProjection::ExistsWithNode {
            node_output_name,
            boolean_output_name,
        } => (
            vec![
                (node_output_name.clone(), ColumnType::Node),
                (boolean_output_name.clone(), ColumnType::Boolean),
            ],
            vec![
                (
                    node_output_name.clone(),
                    ColumnType::Node,
                    node_values.ok_or_else(|| {
                        Error::internal("resident pattern-count node column disappeared")
                    })?,
                ),
                (
                    boolean_output_name.clone(),
                    ColumnType::Boolean,
                    scalar_values,
                ),
            ],
            rows.len(),
        ),
    };
    let batch_rows = context.max_batch_rows.max(1);
    let mut batches = Vec::new();
    // All backend provenance, canonical row identities, labels, and aligned values are validated
    // before the first client-visible stream item.
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    for start in (0..output_row_count).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(output_row_count);
        let batch = ResultBatch {
            row_count: end - start,
            columns: columns
                .iter()
                .map(|(name, value_type, values)| ResultColumn {
                    name: name.clone(),
                    value_type: value_type.clone(),
                    values: values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_pattern_pair_predicate_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPatternPairPredicatePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if !resident_catalog_matches_canonical(context) {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident paired Pattern1 catalog does not match the canonical graph catalog",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident paired Pattern1 backend does not own the requested canonical snapshot",
        ));
    }

    check_execution(context)?;
    let raw = pinned.execute_pattern_predicate_pairs(&compiled.request, &context.cancellation)?;
    let validated = raw.validate(&compiled.request, pinned.kind())?;
    check_execution(context)?;
    let (n_rows, m_rows) = validated.into_columns();
    if n_rows.len() != m_rows.len() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident paired Pattern1 columns are misaligned",
        ));
    }

    let graph = GraphReadView::new(context.graph);
    let mut n_values = Vec::with_capacity(n_rows.len());
    let mut m_values = Vec::with_capacity(m_rows.len());
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for (index, (n_dense, m_dense)) in n_rows.iter().zip(&m_rows).enumerate() {
        if index.is_multiple_of(4096) {
            check_execution(context)?;
        }
        let n_node = context.graph.node_dense(*n_dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                format!(
                    "resident paired Pattern1 selected a missing or deleted `{}` node",
                    compiled.n_variable
                ),
            )
        })?;
        let m_node = context.graph.node_dense(*m_dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                format!(
                    "resident paired Pattern1 selected a missing or deleted `{}` node",
                    compiled.m_variable
                ),
            )
        })?;
        if !plan.read_layers.contains_layer(n_node.layer())
            || !plan.read_layers.contains_layer(m_node.layer())
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident paired Pattern1 selected a node outside the query's visible layers",
            ));
        }
        let n_materialized = materialize_node(&graph, *n_dense)?;
        let m_materialized = materialize_node(&graph, *m_dense)?;
        dependencies
            .entities
            .insert(EntityDependency::Node(n_node.id()), n_node.revision());
        dependencies
            .entities
            .insert(EntityDependency::Node(m_node.id()), m_node.revision());
        n_values.push(ResultValue::Node(n_materialized));
        m_values.push(ResultValue::Node(m_materialized));
    }

    let value_type = if n_values.is_empty() {
        ColumnType::Null
    } else {
        ColumnType::Node
    };
    let schema = vec![
        (compiled.n_output_name.clone(), value_type.clone()),
        (compiled.m_output_name.clone(), value_type.clone()),
    ];
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);

    // The device frame, every receipt, aligned pair columns, canonical nodes, and dependencies
    // are validated before the first client-visible item. A corrupt or stale result therefore
    // cannot leak a schema or a partial row batch.
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    for start in (0..n_values.len()).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(n_values.len());
        let batch = ResultBatch {
            row_count: end - start,
            columns: vec![
                ResultColumn {
                    name: compiled.n_output_name.clone(),
                    value_type: value_type.clone(),
                    values: n_values[start..end].to_vec(),
                },
                ResultColumn {
                    name: compiled.m_output_name.clone(),
                    value_type: value_type.clone(),
                    values: m_values[start..end].to_vec(),
                },
            ],
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_pattern_predicate_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPatternPredicatePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if !resident_catalog_matches_canonical(context) {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident Pattern1 catalog does not match the canonical graph catalog",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident Pattern1 backend does not own the requested canonical snapshot",
        ));
    }

    check_execution(context)?;
    let raw = pinned.execute_pattern_predicate(&compiled.request, &context.cancellation)?;
    let validated = raw.validate(&compiled.request, pinned.kind())?;
    check_execution(context)?;

    let rows = validated.into_rows();
    if rows.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident Pattern1 rows are not unique and ascending",
        ));
    }

    let graph = GraphReadView::new(context.graph);
    let mut values = Vec::with_capacity(rows.len());
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dense in &rows {
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident Pattern1 selected a missing or deleted canonical node",
            )
        })?;
        if !plan.read_layers.contains_layer(node.layer()) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident Pattern1 selected a node outside the query's visible layers",
            ));
        }
        let materialized = materialize_node(&graph, *dense)?;
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
        values.push(ResultValue::Node(materialized));
    }

    let value_type = if values.is_empty() {
        ColumnType::Null
    } else {
        ColumnType::Node
    };
    let schema = vec![(compiled.output_name.clone(), value_type.clone())];
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);

    // Everything derived from the private raw result is validated and materialized before the
    // first client-visible item. Provenance or canonical-boundary failures therefore emit no
    // schema and no partial batch.
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    for start in (0..values.len()).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(values.len());
        let batch = ResultBatch {
            row_count: end - start,
            columns: vec![ResultColumn {
                name: compiled.output_name.clone(),
                value_type: value_type.clone(),
                values: values[start..end].to_vec(),
            }],
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_row_match_merge_relationship_plan(
    plan: &PhysicalPlan,
    request: &crate::execution::ResidentRowMutationRequest,
    validated: &ValidatedResidentRowMatchMergeRelationship,
    context: &ExecutionContext<'_>,
) -> Result<ExecutionOutput> {
    let program = request.match_merge_relationship.as_ref().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "validated generalized row mutation lost its immutable program",
        )
    })?;
    let read_dependencies = validated
        .read_dependencies()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dependency in &read_dependencies {
        match dependency {
            ResidentMutationReadDependency::Node(dense) => {
                let node = context.graph.node_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation read set names a missing node",
                    )
                })?;
                if node.revision() > context.graph.revision() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation read set names a node from a future revision",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
            }
            ResidentMutationReadDependency::Relationship(dense) => {
                let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation read set names a missing relationship",
                    )
                })?;
                if edge.revision() > context.graph.revision() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation read set names a relationship from a future revision",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Relationship(edge.id()), edge.revision());
            }
        }
    }

    // Resolve every backend-authored binding against the immutable canonical image before the
    // first catalog name or graph effect is published. This is identity validation only; MATCH
    // and MERGE membership remain backend work proven by the sealed result and receipts.
    let relationship_token = program
        .relationship_type_tokens
        .get(usize::from(program.relationship.relationship_type))
        .copied()
        .flatten();
    let mut created_node_ids = BTreeSet::new();
    let mut created_relationship_ids = BTreeSet::new();
    for row in validated.work_rows() {
        let matched_dense = row.matched_node.dense_row.ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "generalized row mutation MATCH returned a statement-local node",
            )
        })?;
        let matched = context.graph.node_dense(matched_dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "generalized row mutation MATCH target disappeared",
            )
        })?;
        if row.matched_node.created_by.is_some()
            || matched.id().0 != row.matched_node.target_id
            || !read_dependencies.contains(&ResidentMutationReadDependency::Node(matched_dense))
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "generalized row mutation MATCH target has a wrong identity or missing dependency",
            ));
        }

        match (row.merged_node.dense_row, row.merged_node.created_by) {
            (Some(dense), None) => {
                let node = context.graph.node_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation existing MERGE node disappeared",
                    )
                })?;
                if node.id().0 != row.merged_node.target_id
                    || !read_dependencies.contains(&ResidentMutationReadDependency::Node(dense))
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation existing MERGE node has a wrong identity or missing dependency",
                    ));
                }
            }
            (None, Some(_)) => {
                if context
                    .graph
                    .contains_node_id(NodeId(row.merged_node.target_id))
                {
                    return Err(Error::new(
                        ErrorCode::TransactionConflict,
                        "generalized row mutation created node identity already exists",
                    ));
                }
                created_node_ids.insert(row.merged_node.target_id);
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "generalized row mutation MERGE node mixed immutable and statement-local identity",
                ));
            }
        }

        match (
            row.merged_relationship.dense_row,
            row.merged_relationship.created_by,
        ) {
            (Some(dense), None) => {
                let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation existing MERGE relationship disappeared",
                    )
                })?;
                if edge.id().0 != row.merged_relationship.target_id
                    || edge.source().0 != row.merged_node.target_id
                    || edge.target().0 != row.matched_node.target_id
                    || relationship_token != Some(edge.relationship_type())
                    || !read_dependencies
                        .contains(&ResidentMutationReadDependency::Relationship(dense))
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation existing relationship has a wrong identity, direction, type, or dependency",
                    ));
                }
            }
            (None, Some(_)) => {
                if context
                    .graph
                    .contains_edge_id(EdgeId(row.merged_relationship.target_id))
                {
                    return Err(Error::new(
                        ErrorCode::TransactionConflict,
                        "generalized row mutation created relationship identity already exists",
                    ));
                }
                created_relationship_ids.insert(row.merged_relationship.target_id);
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "generalized row mutation MERGE relationship mixed immutable and statement-local identity",
                ));
            }
        }
    }

    let mut intent_node_ids = BTreeSet::new();
    let mut intent_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { .. } => {
                if !created_node_ids.contains(&intent.target_id)
                    || !intent_node_ids.insert(intent.target_id)
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation node intent does not name one create leader",
                    ));
                }
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                source_node_id,
                target_node_id,
                ..
            } => {
                if !created_relationship_ids.contains(&intent.target_id)
                    || !intent_relationship_ids.insert(intent.target_id)
                    || (!created_node_ids.contains(source_node_id)
                        && !context.graph.contains_node_id(NodeId(*source_node_id)))
                    || (!created_node_ids.contains(target_node_id)
                        && !context.graph.contains_node_id(NodeId(*target_node_id)))
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation relationship intent has a foreign identity or endpoint",
                    ));
                }
            }
        }
    }
    if intent_node_ids != created_node_ids || intent_relationship_ids != created_relationship_ids {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "generalized row mutation did not publish exactly its statement-local leaders",
        ));
    }

    let row_count = validated.work_rows().len();
    let mut decoded_columns = Vec::with_capacity(validated.columns().len());
    for column in validated.columns() {
        if column.values.len() != row_count
            || column.validity.len() != row_count
            || column.validity.iter().any(|valid| *valid != 1)
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "generalized row mutation integer output changed after validation",
            ));
        }
        decoded_columns.push(
            column
                .values
                .iter()
                .copied()
                .map(|value| ResultValue::Scalar(ScalarValue::Integer(value)))
                .collect::<Vec<_>>(),
        );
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    let mut published_node_ids = BTreeSet::new();
    let mut published_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { labels, properties } => {
                if !published_node_ids.insert(intent.target_id)
                    || state.graph.node(NodeId(intent.target_id)).is_some()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation CREATE node reused a canonical identity",
                    ));
                }
                let mut resolved_labels = Vec::with_capacity(labels.len());
                for label in labels {
                    let name = request
                        .program
                        .label_names
                        .get(usize::from(*label))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "generalized row mutation CREATE label name disappeared",
                            )
                        })?;
                    resolved_labels.push(intern_label(name, &mut state)?);
                }
                resolved_labels.sort_unstable();
                resolved_labels.dedup();
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "generalized row mutation CREATE node duplicated a key property",
                        ));
                    }
                    let name = request
                        .program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "generalized row mutation CREATE node property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_node_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertNode(NodeInput {
                        id: NodeId(intent.target_id),
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        labels: resolved_labels,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_node_id =
                    state
                        .next_node_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "node ID space exhausted")
                        })?);
                state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
                state.stats.labels_added =
                    state.stats.labels_added.saturating_add(labels.len() as u64);
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                relationship_type,
                source_node_id,
                target_node_id,
                properties,
            } => {
                let edge_id = EdgeId(intent.target_id);
                if !published_relationship_ids.insert(intent.target_id)
                    || state.graph.edge(edge_id).is_some()
                    || state.graph.node(NodeId(*source_node_id)).is_none()
                    || state.graph.node(NodeId(*target_node_id)).is_none()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "generalized row mutation CREATE relationship reused an identity or lost an endpoint",
                    ));
                }
                let relationship_name = program
                    .relationship_type_names
                    .get(usize::from(*relationship_type))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "generalized row mutation CREATE relationship type disappeared",
                        )
                    })?;
                let relationship_type = intern_relationship_type(relationship_name, &mut state)?;
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "generalized row mutation CREATE relationship duplicated a key property",
                        ));
                    }
                    let name = request
                        .program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "generalized row mutation CREATE relationship property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_edge_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertEdge(EdgeInput {
                        id: edge_id,
                        source: NodeId(*source_node_id),
                        target: NodeId(*target_node_id),
                        relationship_type,
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_edge_id =
                    state
                        .next_edge_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(
                                ErrorCode::ResultBudgetExceeded,
                                "relationship ID space exhausted",
                            )
                        })?);
                state.stats.relationships_created =
                    state.stats.relationships_created.saturating_add(1);
            }
        }
    }

    let output_type = if row_count == 0 {
        ColumnType::Null
    } else {
        ColumnType::Integer
    };
    let schema = program
        .integer_outputs
        .iter()
        .map(|output| (output.name.clone(), output_type.clone()))
        .collect::<Vec<_>>();
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..row_count).step_by(batch_rows) {
        let end = start.saturating_add(batch_rows).min(row_count);
        batches.push(ResultBatch {
            row_count: end - start,
            columns: program
                .integer_outputs
                .iter()
                .zip(&decoded_columns)
                .map(|(output, values)| ResultColumn {
                    name: output.name.clone(),
                    value_type: output_type.clone(),
                    values: values[start..end].to_vec(),
                })
                .collect(),
        });
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

#[allow(clippy::too_many_lines)]
pub(super) fn execute_resident_bound_relationship_merge_plan(
    plan: &PhysicalPlan,
    request: &crate::execution::ResidentRowMutationRequest,
    validated: &ValidatedResidentRowBoundRelationshipMerge,
    context: &ExecutionContext<'_>,
) -> Result<ExecutionOutput> {
    let body = request.bound_relationship_merge_body().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "validated bound relationship MERGE lost its immutable program",
        )
    })?;
    let program = &body.program;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dependency in validated.read_dependencies() {
        match *dependency {
            ResidentMutationReadDependency::Node(dense) => {
                let node = context.graph.node_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE dependency names a missing node",
                    )
                })?;
                if node.revision() > context.graph.revision()
                    || !plan.read_layers.contains_layer(node.layer())
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE node dependency is outside the pinned generation",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
            }
            ResidentMutationReadDependency::Relationship(dense) => {
                let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE dependency names a missing relationship",
                    )
                })?;
                if edge.revision() > context.graph.revision()
                    || !plan.read_layers.contains_layer(edge.layer())
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE relationship dependency is outside the pinned generation",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Relationship(edge.id()), edge.revision());
            }
        }
    }

    let mut deleted_nodes = BTreeSet::new();
    let mut deleted_relationships = BTreeSet::new();
    let mut prior_delete_order = None::<(bool, u64)>;
    for intent in validated.delete_intents() {
        let stage = body
            .schedule
            .stages
            .get(usize::from(intent.stage))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound relationship DELETE intent names a missing schedule stage",
                )
            })?;
        let ResidentRowBoundRelationshipStage::Delete { targets, .. } = stage else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE intent names a non-DELETE schedule stage",
            ));
        };
        let target = targets.get(usize::from(intent.target)).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE intent names a missing target expression",
            )
        })?;
        if target.entity >= program.entity_slot_count {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE intent changed its immutable entity provenance",
            ));
        }
        let order = (
            intent.entity.kind == EntityKind::Node,
            intent.entity.target_id,
        );
        if prior_delete_order.is_some_and(|prior| prior >= order) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE intents are not unique relationship-first stable IDs",
            ));
        }
        prior_delete_order = Some(order);
        match (
            intent.entity.kind,
            intent.entity.dense_row,
            intent.entity.created_by,
        ) {
            (EntityKind::Node, Some(dense), None) => {
                let node = context.graph.node_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE node target disappeared",
                    )
                })?;
                if node.id().0 != intent.entity.target_id
                    || !validated
                        .read_dependencies()
                        .contains(&ResidentMutationReadDependency::Node(dense))
                    || !deleted_nodes.insert(intent.entity.target_id)
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE node target changed identity or dependency",
                    ));
                }
            }
            (EntityKind::Relationship, Some(dense), None) => {
                let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE relationship target disappeared",
                    )
                })?;
                if edge.id().0 != intent.entity.target_id
                    || !validated
                        .read_dependencies()
                        .contains(&ResidentMutationReadDependency::Relationship(dense))
                    || !deleted_relationships.insert(intent.entity.target_id)
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE relationship target changed identity or dependency",
                    ));
                }
            }
            (EntityKind::Node, None, Some(origin)) => {
                let local_target_matches = matches!(
                    program.commands.get(usize::from(origin.command)),
                    Some(ResidentRowCreateCommand::CreateNode(command))
                        if command.output_entity == target.entity
                            && origin.work_row == intent.work_row
                );
                if !local_target_matches
                    || context
                        .graph
                        .contains_node_id(NodeId(intent.entity.target_id))
                    || !deleted_nodes.insert(intent.entity.target_id)
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE statement-local node changed creation provenance",
                    ));
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "bound relationship DELETE intent mixed immutable and statement-local provenance",
                ));
            }
        }
    }

    let mut command_after_delete = vec![false; program.commands.len()];
    let mut saw_delete = false;
    for stage in &body.schedule.stages {
        match stage {
            ResidentRowBoundRelationshipStage::Delete { .. } => saw_delete = true,
            ResidentRowBoundRelationshipStage::Command { command } => {
                if let Some(after_delete) = command_after_delete.get_mut(usize::from(*command)) {
                    *after_delete = saw_delete;
                }
            }
            ResidentRowBoundRelationshipStage::Unwind { .. }
            | ResidentRowBoundRelationshipStage::Project { .. } => {}
        }
    }

    let mut created_nodes = BTreeMap::new();
    let mut created_relationships = BTreeMap::new();
    for row in validated.work_rows() {
        for entity in &row.entities {
            match (entity.kind, entity.dense_row, entity.created_by) {
                (EntityKind::Node, Some(dense), None) => {
                    let node = context.graph.node_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE node binding disappeared",
                        )
                    })?;
                    if node.id().0 != entity.target_id
                        || !validated
                            .read_dependencies()
                            .contains(&ResidentMutationReadDependency::Node(dense))
                    {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE node binding has a wrong identity or dependency",
                        ));
                    }
                }
                (EntityKind::Node, None, Some(origin)) => {
                    if context.graph.contains_node_id(NodeId(entity.target_id))
                        || created_nodes
                            .insert(entity.target_id, origin)
                            .is_some_and(|prior| prior != origin)
                    {
                        return Err(Error::new(
                            ErrorCode::TransactionConflict,
                            "bound relationship MERGE created node identity already exists or changed provenance",
                        ));
                    }
                }
                (EntityKind::Relationship, Some(dense), None) => {
                    let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE relationship binding disappeared",
                        )
                    })?;
                    if edge.id().0 != entity.target_id
                        || !validated
                            .read_dependencies()
                            .contains(&ResidentMutationReadDependency::Relationship(dense))
                    {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE relationship binding has a wrong identity or dependency",
                        ));
                    }
                }
                (EntityKind::Relationship, None, Some(origin)) => {
                    if context.graph.contains_edge_id(EdgeId(entity.target_id))
                        || created_relationships
                            .insert(entity.target_id, origin)
                            .is_some_and(|prior| prior != origin)
                    {
                        return Err(Error::new(
                            ErrorCode::TransactionConflict,
                            "bound relationship MERGE created identity already exists or changed provenance",
                        ));
                    }
                }
                _ => {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE entity mixed immutable and statement-local provenance",
                    ));
                }
            }
        }
    }

    for (command_index, (command, semantics)) in
        program.commands.iter().zip(&body.commands).enumerate()
    {
        if !command_after_delete[command_index]
            || !matches!(semantics, ResidentRowBoundRelationshipCommand::MergeNode)
        {
            continue;
        }
        let ResidentRowCreateCommand::CreateNode(command) = command else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship post-DELETE node MERGE lost structural alignment",
            ));
        };
        if validated.work_rows().iter().any(|row| {
            row.entities
                .get(usize::from(command.output_entity))
                .is_some_and(|entity| {
                    entity.kind != EntityKind::Node
                        || (entity.created_by.is_none()
                            && deleted_nodes.contains(&entity.target_id))
                })
        }) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship post-DELETE node MERGE reused a tombstoned entity",
            ));
        }
    }

    // Verify every immutable or statement-local relationship result against its command-local
    // endpoint, direction, type, and exact key-property semantics. This is a publication
    // integrity check over the backend-authored work relation, not host-side candidate selection.
    for (command_index, (command, semantics)) in
        program.commands.iter().zip(&body.commands).enumerate()
    {
        let command_index = u16::try_from(command_index).map_err(|_| {
            Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship MERGE command index exceeds u16",
            )
        })?;
        let ResidentRowCreateCommand::CreateRelationship(command) = command else {
            continue;
        };
        let direction = match semantics {
            ResidentRowBoundRelationshipCommand::MatchRelationship { direction, .. }
            | ResidentRowBoundRelationshipCommand::MergeRelationship { direction } => *direction,
            ResidentRowBoundRelationshipCommand::CreateRelationship => {
                ResidentRowBoundRelationshipDirection::Directed
            }
            ResidentRowBoundRelationshipCommand::MatchNode { .. }
            | ResidentRowBoundRelationshipCommand::MatchNodeIncludingWrites { .. }
            | ResidentRowBoundRelationshipCommand::CreateNode
            | ResidentRowBoundRelationshipCommand::MergeNode => continue,
        };
        for row in validated.work_rows() {
            let relationship = row
                .entities
                .get(usize::from(command.output_entity))
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE output entity slot disappeared",
                    )
                })?;
            let source = row
                .entities
                .get(usize::from(command.source_entity))
                .filter(|entity| entity.kind == EntityKind::Node)
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE source endpoint disappeared",
                    )
                })?;
            let target = row
                .entities
                .get(usize::from(command.target_entity))
                .filter(|entity| entity.kind == EntityKind::Node)
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE target endpoint disappeared",
                    )
                })?;
            if command_after_delete[usize::from(command_index)]
                && (deleted_nodes.contains(&source.target_id)
                    || deleted_nodes.contains(&target.target_id)
                    || (relationship.created_by.is_none()
                        && deleted_relationships.contains(&relationship.target_id)))
            {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "bound relationship post-DELETE MERGE reused a tombstoned endpoint or relationship",
                ));
            }
            match (relationship.dense_row, relationship.created_by) {
                (Some(dense), None) => {
                    if matches!(
                        semantics,
                        ResidentRowBoundRelationshipCommand::CreateRelationship
                    ) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "ordered relationship CREATE reused an immutable relationship",
                        ));
                    }
                    let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE existing edge disappeared",
                        )
                    })?;
                    let endpoints_match = (edge.source().0 == source.target_id
                        && edge.target().0 == target.target_id)
                        || (direction == ResidentRowBoundRelationshipDirection::Undirected
                            && edge.source().0 == target.target_id
                            && edge.target().0 == source.target_id);
                    let type_matches = match semantics {
                        ResidentRowBoundRelationshipCommand::MatchRelationship {
                            relationship_types,
                            ..
                        } if relationship_types.is_empty() => true,
                        ResidentRowBoundRelationshipCommand::MatchRelationship {
                            relationship_types,
                            ..
                        } => relationship_types.iter().any(|relationship_type| {
                            program
                                .relationship_type_tokens
                                .get(usize::from(*relationship_type))
                                .copied()
                                .flatten()
                                == Some(edge.relationship_type())
                        }),
                        ResidentRowBoundRelationshipCommand::MergeRelationship { .. } => {
                            program
                                .relationship_type_tokens
                                .get(usize::from(command.relationship_type))
                                .copied()
                                .flatten()
                                == Some(edge.relationship_type())
                        }
                        ResidentRowBoundRelationshipCommand::MatchNode { .. }
                        | ResidentRowBoundRelationshipCommand::MatchNodeIncludingWrites {
                            ..
                        }
                        | ResidentRowBoundRelationshipCommand::CreateNode
                        | ResidentRowBoundRelationshipCommand::CreateRelationship
                        | ResidentRowBoundRelationshipCommand::MergeNode => false,
                    };
                    if !endpoints_match || !type_matches {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE selected an immutable relationship with wrong direction, endpoints, or type",
                        ));
                    }
                    for property in &command.properties {
                        if body
                            .schedule
                            .property_bindings
                            .binary_search_by(|binding| {
                                (binding.command, binding.property_name)
                                    .cmp(&(command_index, property.property_name))
                            })
                            .is_ok()
                        {
                            // The sealed schedule validator has already replayed the work-row
                            // value slot and proved the selected candidate's exact dynamic key.
                            // The structural property is deliberately only a placeholder here.
                            continue;
                        }
                        let expected = resident_row_bound_property_value(
                            &request.input,
                            program,
                            row.source_row,
                            &property.value,
                        )?;
                        let actual = program
                            .property_tokens
                            .get(usize::from(property.property_name))
                            .copied()
                            .flatten()
                            .and_then(|property| edge.property(property))
                            .unwrap_or(ScalarValue::Null);
                        if matches!(expected, ScalarValue::Null) || actual != expected {
                            return Err(Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE selected an immutable relationship with a non-exact key property",
                            ));
                        }
                    }
                }
                (None, Some(origin)) => {
                    let intent = validated
                        .intents()
                        .iter()
                        .find(|intent| {
                            intent.target_id == relationship.target_id
                                && intent.command == origin.command
                                && matches!(
                                    &intent.action,
                                    ResidentRowMutationWorkIntentAction::CreateRelationship { .. }
                                )
                        })
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE statement-local match lost its creation intent",
                            )
                        })?;
                    let ResidentRowMutationWorkIntentAction::CreateRelationship {
                        relationship_type,
                        source_node_id,
                        target_node_id,
                        properties,
                    } = &intent.action
                    else {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE statement-local match names a non-relationship intent",
                        ));
                    };
                    let endpoints_match = (*source_node_id == source.target_id
                        && *target_node_id == target.target_id)
                        || (direction == ResidentRowBoundRelationshipDirection::Undirected
                            && *source_node_id == target.target_id
                            && *target_node_id == source.target_id);
                    let type_matches = match semantics {
                        ResidentRowBoundRelationshipCommand::MatchRelationship {
                            relationship_types,
                            ..
                        } => {
                            relationship_types.is_empty()
                                || relationship_types.contains(relationship_type)
                        }
                        ResidentRowBoundRelationshipCommand::MergeRelationship { .. } => {
                            *relationship_type == command.relationship_type
                        }
                        ResidentRowBoundRelationshipCommand::CreateRelationship => {
                            *relationship_type == command.relationship_type
                                && origin.command == command_index
                        }
                        ResidentRowBoundRelationshipCommand::MatchNode { .. }
                        | ResidentRowBoundRelationshipCommand::MatchNodeIncludingWrites {
                            ..
                        }
                        | ResidentRowBoundRelationshipCommand::CreateNode
                        | ResidentRowBoundRelationshipCommand::MergeNode => false,
                    };
                    if intent.command != origin.command
                        || intent.work_row != origin.work_row
                        || !endpoints_match
                        || !type_matches
                    {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE selected a statement-local relationship with wrong provenance, direction, endpoints, or type",
                        ));
                    }
                    for property in &command.properties {
                        if body
                            .schedule
                            .property_bindings
                            .binary_search_by(|binding| {
                                (binding.command, binding.property_name)
                                    .cmp(&(command_index, property.property_name))
                            })
                            .is_ok()
                        {
                            // Dynamic properties were already replayed from the sealed schedule
                            // and compared with this intent by result validation.
                            continue;
                        }
                        let expected = resident_row_bound_property_value(
                            &request.input,
                            program,
                            row.source_row,
                            &property.value,
                        )?;
                        let actual = properties
                            .binary_search_by_key(&property.property_name, |property| {
                                property.property_name
                            })
                            .ok()
                            .map(|index| properties[index].value.clone())
                            .unwrap_or(ScalarValue::Null);
                        if matches!(expected, ScalarValue::Null) || actual != expected {
                            return Err(Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE selected a statement-local relationship with a non-exact key property",
                            ));
                        }
                    }
                }
                _ => {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE selected a relationship with mixed provenance",
                    ));
                }
            }
        }
    }

    let mut intent_node_ids = BTreeSet::new();
    let mut intent_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { .. } => {
                let Some(origin) = created_nodes.get(&intent.target_id).copied() else {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE intent names a foreign node",
                    ));
                };
                if !intent_node_ids.insert(intent.target_id)
                    || intent.command != origin.command
                    || intent.work_row != origin.work_row
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE node intent duplicated or changed creation leadership",
                    ));
                }
                let command = match program.commands.get(usize::from(intent.command)) {
                    Some(ResidentRowCreateCommand::CreateNode(command)) => command,
                    _ => {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE node-intent command disappeared",
                        ));
                    }
                };
                if validated.work_rows().iter().all(|row| {
                    row.entities
                        .get(usize::from(command.output_entity))
                        .is_none_or(|entity| entity.target_id != intent.target_id)
                }) {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE node creation has no result-row binding",
                    ));
                }
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                source_node_id,
                target_node_id,
                ..
            } => {
                let Some(origin) = created_relationships.get(&intent.target_id).copied() else {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE intent names a foreign relationship",
                    ));
                };
                if !intent_relationship_ids.insert(intent.target_id)
                    || intent.command != origin.command
                    || intent.work_row != origin.work_row
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE relationship intent duplicated or changed creation leadership",
                    ));
                }
                let command = match program.commands.get(usize::from(intent.command)) {
                    Some(ResidentRowCreateCommand::CreateRelationship(command)) => command,
                    _ => {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE relationship-intent command disappeared",
                        ));
                    }
                };
                let matching_row = validated.work_rows().iter().find(|row| {
                    row.entities
                        .get(usize::from(command.output_entity))
                        .is_some_and(|entity| entity.target_id == intent.target_id)
                });
                let Some(row) = matching_row else {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE relationship creation has no result-row binding",
                    ));
                };
                if row
                    .entities
                    .get(usize::from(command.source_entity))
                    .is_none_or(|entity| entity.target_id != *source_node_id)
                    || row
                        .entities
                        .get(usize::from(command.target_entity))
                        .is_none_or(|entity| entity.target_id != *target_node_id)
                    || (!created_nodes.contains_key(source_node_id)
                        && !context.graph.contains_node_id(NodeId(*source_node_id)))
                    || (!created_nodes.contains_key(target_node_id)
                        && !context.graph.contains_node_id(NodeId(*target_node_id)))
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE intent endpoints disagree with their bound row",
                    ));
                }
            }
        }
    }
    if intent_node_ids.len() != created_nodes.len()
        || intent_relationship_ids.len() != created_relationships.len()
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "bound relationship MERGE intents do not cover unique node and relationship creations exactly once",
        ));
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    for intent in validated.delete_intents() {
        let ResidentRowBoundRelationshipStage::Delete { detach, .. } = body
            .schedule
            .stages
            .get(usize::from(intent.stage))
            .ok_or_else(|| Error::internal("validated DELETE stage disappeared"))?
        else {
            return Err(Error::internal(
                "validated DELETE intent changed schedule-stage kind",
            ));
        };
        if intent.entity.created_by.is_some() {
            // Statement-local targets are published from their sealed CREATE intent first, then
            // tombstoned below in lexical CREATE-before-DELETE order.
            continue;
        }
        match intent.entity.kind {
            EntityKind::Relationship => {
                let edge = EdgeId(intent.entity.target_id);
                if state.graph.edge(edge).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE relationship disappeared before publication",
                    ));
                }
                apply_mutation(
                    &mut state,
                    GraphMutation::DeleteEdge {
                        edge,
                        revision: context.mutation_revision,
                    },
                )?;
                state.stats.relationships_deleted =
                    state.stats.relationships_deleted.saturating_add(1);
            }
            EntityKind::Node => {
                let node = NodeId(intent.entity.target_id);
                if state.graph.node(node).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship DELETE node disappeared before publication",
                    ));
                }
                apply_mutation(
                    &mut state,
                    GraphMutation::DeleteNode {
                        node,
                        detach: *detach,
                        revision: context.mutation_revision,
                    },
                )
                .map_err(|error| {
                    if !*detach
                        && error.code == ErrorCode::QueryType
                        && error.message == "node still has relationships"
                    {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "backend authorized an ordinary DELETE for a connected node",
                        )
                    } else {
                        error
                    }
                })?;
                state.stats.nodes_deleted = state.stats.nodes_deleted.saturating_add(1);
            }
        }
    }
    let mut published_node_ids = BTreeSet::new();
    let mut published_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { labels, properties } => {
                if !published_node_ids.insert(intent.target_id)
                    || state.graph.node(NodeId(intent.target_id)).is_some()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE CREATE node reused a canonical identity",
                    ));
                }
                let mut resolved_labels = Vec::with_capacity(labels.len());
                for label in labels {
                    let name = program
                        .label_names
                        .get(usize::from(*label))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE CREATE label name disappeared",
                            )
                        })?;
                    resolved_labels.push(intern_label(name, &mut state)?);
                }
                resolved_labels.sort_unstable();
                resolved_labels.dedup();
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE CREATE node duplicated a property",
                        ));
                    }
                    let name = program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE CREATE node property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_node_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertNode(NodeInput {
                        id: NodeId(intent.target_id),
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        labels: resolved_labels,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_node_id =
                    state
                        .next_node_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "node ID space exhausted")
                        })?);
                state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
                state.stats.labels_added =
                    state.stats.labels_added.saturating_add(labels.len() as u64);
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                relationship_type,
                source_node_id,
                target_node_id,
                properties,
            } => {
                let edge_id = EdgeId(intent.target_id);
                if !published_relationship_ids.insert(intent.target_id)
                    || state.graph.edge(edge_id).is_some()
                    || state.graph.node(NodeId(*source_node_id)).is_none()
                    || state.graph.node(NodeId(*target_node_id)).is_none()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound relationship MERGE CREATE relationship reused an identity or lost an endpoint",
                    ));
                }
                let relationship_name = program
                    .relationship_type_names
                    .get(usize::from(*relationship_type))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE type name disappeared",
                        )
                    })?;
                let relationship_type = intern_relationship_type(relationship_name, &mut state)?;
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE CREATE relationship duplicated a property",
                        ));
                    }
                    let name = program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_edge_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertEdge(EdgeInput {
                        id: edge_id,
                        source: NodeId(*source_node_id),
                        target: NodeId(*target_node_id),
                        relationship_type,
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_edge_id =
                    state
                        .next_edge_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(
                                ErrorCode::ResultBudgetExceeded,
                                "relationship ID space exhausted",
                            )
                        })?);
                state.stats.relationships_created =
                    state.stats.relationships_created.saturating_add(1);
            }
        }
    }

    for intent in validated
        .delete_intents()
        .iter()
        .filter(|intent| intent.entity.created_by.is_some())
    {
        let ResidentRowBoundRelationshipStage::Delete { detach, .. } = body
            .schedule
            .stages
            .get(usize::from(intent.stage))
            .ok_or_else(|| Error::internal("validated local DELETE stage disappeared"))?
        else {
            return Err(Error::internal(
                "validated local DELETE intent changed schedule-stage kind",
            ));
        };
        if intent.entity.kind != EntityKind::Node
            || *detach
            || !published_node_ids.contains(&intent.entity.target_id)
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE published an unsupported statement-local target",
            ));
        }
        let node = NodeId(intent.entity.target_id);
        if state.graph.node(node).is_none() {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound relationship DELETE statement-local node was not created first",
            ));
        }
        apply_mutation(
            &mut state,
            GraphMutation::DeleteNode {
                node,
                detach: false,
                revision: context.mutation_revision,
            },
        )?;
        state.stats.nodes_deleted = state.stats.nodes_deleted.saturating_add(1);
    }

    // Resolve every dynamic source against the canonical graph before publishing any
    // conditional property mutation. This prevents one action in the same result from
    // becoming the source of a later action and preserves the graph-fenced read snapshot.
    let mut sealed_merge_property_modes =
        Vec::with_capacity(validated.merge_property_actions().len());
    for action in validated.merge_property_actions() {
        let mut descriptors = body.merge_property_sets.iter().filter(|descriptor| {
            descriptor.branch == action.branch
                && descriptor.trigger_command == action.trigger_command
                && descriptor.target_entity == action.target_entity
                && descriptor.property_name == action.property_name
        });
        let descriptor = descriptors.next().ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action changed its sealed descriptor identity",
            )
        })?;
        if descriptors.next().is_some() {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action matched ambiguous sealed descriptors",
            ));
        }
        let row = validated
            .work_rows()
            .iter()
            .find(|row| row.work_row == action.work_row && row.source_row == action.source_row)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property action lost its work row",
                )
            })?;
        let expected = match &descriptor.source {
            ResidentRowBoundMergePropertySource::Constant(value) => value.clone(),
            ResidentRowBoundMergePropertySource::EntityProperty {
                entity,
                property_name,
                maximum_payload_bytes,
            } => {
                let source = row.entities.get(usize::from(*entity)).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE property source entity disappeared",
                    )
                })?;
                if source.created_by.is_some() || source.dense_row.is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE property source escaped its immutable match binding",
                    ));
                }
                let source_property_name = program
                    .property_names
                    .get(usize::from(*property_name))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound MERGE source property name disappeared",
                        )
                    })?;
                let value = if let Some(property) = state.graph.property(source_property_name) {
                    match source.kind {
                        EntityKind::Node => state
                            .graph
                            .node(NodeId(source.target_id))
                            .ok_or_else(|| {
                                Error::new(
                                    ErrorCode::CorruptStorage,
                                    "bound MERGE source node disappeared before publication",
                                )
                            })?
                            .property(property)
                            .unwrap_or(ScalarValue::Null),
                        EntityKind::Relationship => state
                            .graph
                            .edge(EdgeId(source.target_id))
                            .ok_or_else(|| {
                                Error::new(
                                    ErrorCode::CorruptStorage,
                                    "bound MERGE source relationship disappeared before publication",
                                )
                            })?
                            .property(property)
                            .unwrap_or(ScalarValue::Null),
                    }
                } else {
                    ScalarValue::Null
                };
                if crate::execution::resident_row_bound_scalar_payload_bytes(&value)?
                    > *maximum_payload_bytes
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE property source exceeded its sealed payload bound",
                    ));
                }
                value
            }
        };
        if action.value != expected {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action changed its sealed scalar source",
            ));
        }
        sealed_merge_property_modes.push(descriptor.mode);
    }

    let mut published_merge_property_actions = BTreeSet::new();
    for (action, mode) in validated
        .merge_property_actions()
        .iter()
        .zip(sealed_merge_property_modes)
    {
        let Some((trigger, semantics)) = program
            .commands
            .get(usize::from(action.trigger_command))
            .zip(body.commands.get(usize::from(action.trigger_command)))
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action lost its trigger command",
            ));
        };
        let trigger_entity = match (trigger, semantics) {
            (
                ResidentRowCreateCommand::CreateNode(trigger),
                ResidentRowBoundRelationshipCommand::MergeNode,
            ) => trigger.output_entity,
            (
                ResidentRowCreateCommand::CreateRelationship(trigger),
                ResidentRowBoundRelationshipCommand::MergeRelationship { .. },
            ) => trigger.output_entity,
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property action escaped node/relationship MERGE",
                ));
            }
        };
        let row = validated
            .work_rows()
            .iter()
            .find(|row| row.work_row == action.work_row && row.source_row == action.source_row)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property action lost its work row",
                )
            })?;
        let trigger_entity = row
            .entities
            .get(usize::from(trigger_entity))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property trigger entity disappeared",
                )
            })?;
        let is_creation_leader = trigger_entity.created_by
            == Some(crate::execution::ResidentRowCreateEntityOrigin {
                command: action.trigger_command,
                work_row: action.work_row,
            });
        if !matches!(
            (action.branch, is_creation_leader),
            (ResidentRowBoundMergeBranch::Create, true)
                | (ResidentRowBoundMergeBranch::Match, false)
        ) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action fired for the wrong creation/match branch",
            ));
        }
        let target_entity = row
            .entities
            .get(usize::from(action.target_entity))
            .filter(|entity| entity.target_id == action.target_id)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property target disagrees with its sealed row",
                )
            })?;
        if !published_merge_property_actions.insert((
            action.trigger_command,
            action.work_row,
            action.target_entity,
            action.property_name,
        )) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE property action was duplicated",
            ));
        }
        let property_name = program
            .property_names
            .get(usize::from(action.property_name))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE property name disappeared",
                )
            })?;
        let property = intern_property(property_name, &mut state)?;
        let target = match target_entity.kind {
            EntityKind::Node => {
                let node = NodeId(action.target_id);
                if state.graph.node(node).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE property node target disappeared before publication",
                    ));
                }
                PropertyMutationTarget::Node(node)
            }
            EntityKind::Relationship => {
                let edge = EdgeId(action.target_id);
                if state.graph.edge(edge).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE property relationship target disappeared before publication",
                    ));
                }
                PropertyMutationTarget::Relationship(edge)
            }
        };
        match mode {
            ResidentRowBoundMergePropertyMode::Set
            | ResidentRowBoundMergePropertyMode::ReplaceMap => {
                // A catalog-complete ReplaceMap stream carries Null for an absent source
                // key. The ordinary property mutation path interprets Null as removal.
                target.validate(context.graph, property, &action.value)?;
                apply_mutation(
                    &mut state,
                    target.mutation(property, action.value.clone(), context.mutation_revision),
                )?;
            }
        }
        state.stats.properties_set = state.stats.properties_set.saturating_add(1);
    }

    let mut published_merge_label_actions = BTreeSet::new();
    for action in validated.merge_label_actions() {
        let mut descriptors = body.merge_label_sets.iter().filter(|descriptor| {
            descriptor.branch == action.branch
                && descriptor.trigger_command == action.trigger_command
                && descriptor.target_entity == action.target_entity
                && descriptor.labels == action.labels
        });
        let descriptor = descriptors.next().ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE label action changed its sealed descriptor identity",
            )
        })?;
        if descriptors.next().is_some() {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE label action matched ambiguous sealed descriptors",
            ));
        }
        let Some((trigger, semantics)) = program
            .commands
            .get(usize::from(action.trigger_command))
            .zip(body.commands.get(usize::from(action.trigger_command)))
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE label action lost its trigger command",
            ));
        };
        let trigger_entity = match (trigger, semantics) {
            (
                ResidentRowCreateCommand::CreateNode(trigger),
                ResidentRowBoundRelationshipCommand::MergeNode,
            ) => trigger.output_entity,
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE label action escaped node MERGE",
                ));
            }
        };
        let row = validated
            .work_rows()
            .iter()
            .find(|row| row.work_row == action.work_row && row.source_row == action.source_row)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE label action lost its work row",
                )
            })?;
        let trigger_entity = row
            .entities
            .get(usize::from(trigger_entity))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE label trigger entity disappeared",
                )
            })?;
        let is_creation_leader = trigger_entity.created_by
            == Some(crate::execution::ResidentRowCreateEntityOrigin {
                command: action.trigger_command,
                work_row: action.work_row,
            });
        if !matches!(
            (action.branch, is_creation_leader),
            (ResidentRowBoundMergeBranch::Create, true)
                | (ResidentRowBoundMergeBranch::Match, false)
        ) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE label action fired for the wrong creation/match branch",
            ));
        }
        let target = row
            .entities
            .get(usize::from(action.target_entity))
            .filter(|entity| {
                entity.kind == EntityKind::Node && entity.target_id == action.target_id
            })
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE label target disagrees with its sealed row",
                )
            })?;
        if target.target_id != action.target_id
            || !published_merge_label_actions.insert((
                action.trigger_command,
                action.work_row,
                action.target_entity,
                action.labels.clone(),
            ))
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound MERGE label action was duplicated",
            ));
        }
        let node_id = NodeId(action.target_id);
        let existing = state
            .graph
            .node(node_id)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "bound MERGE label node target disappeared before publication",
                )
            })?
            .labels()
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let mut labels = Vec::with_capacity(descriptor.labels.len());
        for label in &descriptor.labels {
            let name = program
                .label_names
                .get(usize::from(*label))
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "bound MERGE label name disappeared",
                    )
                })?;
            let label = intern_label(name, &mut state)?;
            if !existing.contains(&label) {
                labels.push(label);
            }
        }
        labels.sort_unstable();
        labels.dedup();
        if !labels.is_empty() {
            let added = u64::try_from(labels.len()).map_err(|_| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "bound MERGE added-label count exceeds u64",
                )
            })?;
            apply_mutation(
                &mut state,
                GraphMutation::AddNodeLabels {
                    node: node_id,
                    labels,
                    revision: context.mutation_revision,
                },
            )?;
            state.stats.labels_added = state.stats.labels_added.saturating_add(added);
        }
    }

    let mut decoded_columns = Vec::with_capacity(body.outputs.len());
    for (output, column) in body.outputs.iter().zip(validated.columns()) {
        let values = match (output, column) {
            (
                ResidentRowBoundRelationshipOutput::CountRows { .. }
                | ResidentRowBoundRelationshipOutput::CountEntity { .. }
                | ResidentRowBoundRelationshipOutput::CountOptionalUndirectedRelationships { .. },
                ResidentRowBoundRelationshipColumn::Count { value, .. },
            ) => vec![ResultValue::Scalar(ScalarValue::Integer(
                i64::try_from(*value).map_err(|_| {
                    Error::new(
                        ErrorCode::ResultBudgetExceeded,
                        "bound relationship MERGE count exceeds INTEGER",
                    )
                })?,
            ))],
            (
                ResidentRowBoundRelationshipOutput::Entity { .. },
                ResidentRowBoundRelationshipColumn::Entity { values, .. },
            ) => values
                .iter()
                .map(|entity| match entity.kind {
                    EntityKind::Node => {
                        let node = state.graph.node(NodeId(entity.target_id)).ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE result node disappeared",
                            )
                        })?;
                        materialize_node(&state.graph, node.dense()).map(ResultValue::Node)
                    }
                    EntityKind::Relationship => {
                        let edge = state.graph.edge(EdgeId(entity.target_id)).ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE result relationship disappeared",
                            )
                        })?;
                        materialize_edge(&state.graph, edge.dense()).map(ResultValue::Relationship)
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            (
                ResidentRowBoundRelationshipOutput::Labels { .. },
                ResidentRowBoundRelationshipColumn::Entity { values, .. },
            ) => values
                .iter()
                .map(|entity| {
                    if entity.kind != EntityKind::Node {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship labels output changed entity kind",
                        ));
                    }
                    let node = state.graph.node(NodeId(entity.target_id)).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship labels output node disappeared",
                        )
                    })?;
                    render_resident_node_labels(
                        ResultValue::Node(materialize_node(&state.graph, node.dense())?),
                        false,
                    )
                })
                .collect::<Result<Vec<_>>>()?,
            (
                ResidentRowBoundRelationshipOutput::Path {
                    start_entity,
                    relationship_entity,
                    end_entity,
                    ..
                },
                ResidentRowBoundRelationshipColumn::Entity { values, .. },
            ) => validated
                .work_rows()
                .iter()
                .zip(values)
                .map(|(row, relationship)| {
                    let start = row
                        .entities
                        .get(usize::from(*start_entity))
                        .filter(|entity| entity.kind == EntityKind::Node)
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE path start node disappeared",
                            )
                        })?;
                    let sealed_relationship = row
                        .entities
                        .get(usize::from(*relationship_entity))
                        .filter(|entity| entity.kind == EntityKind::Relationship)
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE path relationship disappeared",
                            )
                        })?;
                    let end = row
                        .entities
                        .get(usize::from(*end_entity))
                        .filter(|entity| entity.kind == EntityKind::Node)
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE path end node disappeared",
                            )
                        })?;
                    if relationship != sealed_relationship {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE path column changed its relationship binding",
                        ));
                    }
                    let start = state.graph.node(NodeId(start.target_id)).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE path start node was not published",
                        )
                    })?;
                    let relationship = state
                        .graph
                        .edge(EdgeId(relationship.target_id))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "bound relationship MERGE path relationship was not published",
                            )
                        })?;
                    let end = state.graph.node(NodeId(end.target_id)).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE path end node was not published",
                        )
                    })?;
                    Ok(ResultValue::Path {
                        nodes: vec![
                            materialize_node(&state.graph, start.dense())?,
                            materialize_node(&state.graph, end.dense())?,
                        ],
                        relationships: vec![materialize_edge(&state.graph, relationship.dense())?],
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            (
                ResidentRowBoundRelationshipOutput::Property {
                    entity,
                    property_name,
                    ..
                },
                ResidentRowBoundRelationshipColumn::Scalar { values, .. },
            ) => {
                let property = program
                    .property_names
                    .get(usize::from(*property_name))
                    .and_then(|name| state.graph.property(name));
                for (row, actual) in validated.work_rows().iter().zip(values) {
                    let entity = row.entities.get(usize::from(*entity)).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE property entity disappeared",
                        )
                    })?;
                    let expected = property.map_or(ScalarValue::Null, |property| {
                        match entity.kind {
                            EntityKind::Node => state
                                .graph
                                .node(NodeId(entity.target_id))
                                .and_then(|node| node.property(property)),
                            EntityKind::Relationship => state
                                .graph
                                .edge(EdgeId(entity.target_id))
                                .and_then(|edge| edge.property(property)),
                        }
                        .unwrap_or(ScalarValue::Null)
                    });
                    if *actual != expected {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "bound relationship MERGE scalar output disagrees with its entity property",
                        ));
                    }
                }
                values
                    .iter()
                    .cloned()
                    .map(ResultValue::from_property)
                    .collect::<Result<Vec<_>>>()?
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "bound relationship MERGE validated output changed shape",
                ));
            }
        };
        decoded_columns.push(values);
    }
    let schema = body
        .outputs
        .iter()
        .zip(&decoded_columns)
        .map(|(output, values)| (output.name().to_owned(), result_values_type(values)))
        .collect::<Vec<_>>();
    let row_count = decoded_columns.first().map_or(0, Vec::len);
    if decoded_columns
        .iter()
        .any(|values| values.len() != row_count)
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "bound relationship MERGE final columns have different cardinalities",
        ));
    }
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..row_count).step_by(batch_rows) {
        let end = start.saturating_add(batch_rows).min(row_count);
        batches.push(ResultBatch {
            row_count: end - start,
            columns: body
                .outputs
                .iter()
                .zip(&schema)
                .zip(&decoded_columns)
                .map(|((output, (_, value_type)), values)| ResultColumn {
                    name: output.name().to_owned(),
                    value_type: value_type.clone(),
                    values: values[start..end].to_vec(),
                })
                .collect(),
        });
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

#[allow(clippy::too_many_lines)]
pub(super) fn execute_resident_row_create_plan(
    plan: &PhysicalPlan,
    request: &crate::execution::ResidentRowMutationRequest,
    validated: &ValidatedResidentRowCreate,
    context: &ExecutionContext<'_>,
) -> Result<ExecutionOutput> {
    let body = request.create_body().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "validated resident row CREATE lost its immutable program",
        )
    })?;
    let program = &body.program;

    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dependency in validated.read_dependencies() {
        let ResidentMutationReadDependency::Node(dense) = *dependency else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident row CREATE returned a non-node immutable dependency",
            ));
        };
        let node = context.graph.node_dense(dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident row CREATE dependency names a missing node",
            )
        })?;
        if node.revision() > context.graph.revision()
            || !plan.read_layers.contains_layer(node.layer())
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident row CREATE dependency is outside its immutable visible generation",
            ));
        }
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
    }

    // Re-resolve every backend-authored entity cell before interning any name or publishing any
    // graph effect. This is an identity/generation check only; label selection, Cartesian MATCH,
    // endpoint binding and statement-local provenance were already backend work and are proved by
    // the validated lineage and receipts.
    let mut created_node_ids = BTreeSet::new();
    let mut created_relationship_ids = BTreeSet::new();
    for row in validated.work_rows() {
        for entity in &row.entities {
            match (entity.kind, entity.dense_row, entity.created_by) {
                (EntityKind::Node, Some(dense), None) => {
                    let node = context.graph.node_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE MATCH entity disappeared",
                        )
                    })?;
                    if node.id().0 != entity.target_id
                        || !validated
                            .read_dependencies()
                            .contains(&ResidentMutationReadDependency::Node(dense))
                    {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE MATCH entity has a wrong identity or missing dependency",
                        ));
                    }
                }
                (EntityKind::Node, None, Some(_)) => {
                    if context.graph.contains_node_id(NodeId(entity.target_id))
                        || !created_node_ids.insert(entity.target_id)
                    {
                        return Err(Error::new(
                            ErrorCode::TransactionConflict,
                            "resident row CREATE node identity already exists or is duplicated",
                        ));
                    }
                }
                (EntityKind::Relationship, None, Some(_)) => {
                    if context.graph.contains_edge_id(EdgeId(entity.target_id))
                        || !created_relationship_ids.insert(entity.target_id)
                    {
                        return Err(Error::new(
                            ErrorCode::TransactionConflict,
                            "resident row CREATE relationship identity already exists or is duplicated",
                        ));
                    }
                }
                _ => {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row CREATE entity mixed immutable and statement-local provenance",
                    ));
                }
            }
        }
    }

    let mut intent_node_ids = BTreeSet::new();
    let mut intent_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { .. } => {
                if !created_node_ids.contains(&intent.target_id)
                    || !intent_node_ids.insert(intent.target_id)
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row CREATE node intent does not name exactly one created entity",
                    ));
                }
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                source_node_id,
                target_node_id,
                ..
            } => {
                if !created_relationship_ids.contains(&intent.target_id)
                    || !intent_relationship_ids.insert(intent.target_id)
                    || (!created_node_ids.contains(source_node_id)
                        && !context.graph.contains_node_id(NodeId(*source_node_id)))
                    || (!created_node_ids.contains(target_node_id)
                        && !context.graph.contains_node_id(NodeId(*target_node_id)))
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row CREATE relationship intent has a foreign identity or endpoint",
                    ));
                }
            }
        }
    }
    if intent_node_ids != created_node_ids || intent_relationship_ids != created_relationship_ids {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident row CREATE intents do not cover every statement-local entity exactly once",
        ));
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };

    let mut published_node_ids = BTreeSet::new();
    let mut published_relationship_ids = BTreeSet::new();
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationWorkIntentAction::CreateNode { labels, properties } => {
                if !published_node_ids.insert(intent.target_id)
                    || state.graph.node(NodeId(intent.target_id)).is_some()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row CREATE node publication reused an identity",
                    ));
                }
                let mut resolved_labels = Vec::with_capacity(labels.len());
                for label in labels {
                    let name = program
                        .label_names
                        .get(usize::from(*label))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident row CREATE label name disappeared",
                            )
                        })?;
                    resolved_labels.push(intern_label(name, &mut state)?);
                }
                resolved_labels.sort_unstable();
                resolved_labels.dedup();
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE node duplicated a property",
                        ));
                    }
                    let name = program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident row CREATE node property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_node_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertNode(NodeInput {
                        id: NodeId(intent.target_id),
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        labels: resolved_labels,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_node_id =
                    state
                        .next_node_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "node ID space exhausted")
                        })?);
                state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
                state.stats.labels_added =
                    state.stats.labels_added.saturating_add(labels.len() as u64);
            }
            ResidentRowMutationWorkIntentAction::CreateRelationship {
                relationship_type,
                source_node_id,
                target_node_id,
                properties,
            } => {
                if !published_relationship_ids.insert(intent.target_id)
                    || state.graph.edge(EdgeId(intent.target_id)).is_some()
                    || state.graph.node(NodeId(*source_node_id)).is_none()
                    || state.graph.node(NodeId(*target_node_id)).is_none()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row CREATE relationship publication lost an endpoint or reused an identity",
                    ));
                }
                let relationship_name = program
                    .relationship_type_names
                    .get(usize::from(*relationship_type))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE relationship type disappeared",
                        )
                    })?;
                let relationship_type = intern_relationship_type(relationship_name, &mut state)?;
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE relationship duplicated a property",
                        ));
                    }
                    let name = program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident row CREATE relationship property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_edge_properties(context.graph, &resolved_properties)?;
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertEdge(EdgeInput {
                        id: EdgeId(intent.target_id),
                        source: NodeId(*source_node_id),
                        target: NodeId(*target_node_id),
                        relationship_type,
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_edge_id =
                    state
                        .next_edge_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(
                                ErrorCode::ResultBudgetExceeded,
                                "relationship ID space exhausted",
                            )
                        })?);
                state.stats.relationships_created =
                    state.stats.relationships_created.saturating_add(1);
            }
        }
    }

    let (output_names, decoded_columns, row_count) = if let Some(continuation) =
        &program.continuation
    {
        let relation = validated.final_relation().ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "validated resident row CREATE continuation lost its final relation",
            )
        })?;
        let mut decoded = Vec::with_capacity(continuation.outputs.len());
        for (output, column) in continuation.outputs.iter().zip(&relation.columns) {
            let values = match (output.source, column) {
                    (
                        ResidentRowCreateProjectionSource::Entity(entity_slot),
                        ResidentRowCreateContinuationColumn::Entity { .. },
                    ) => relation
                        .work_rows
                        .iter()
                        .map(|work_row| {
                            let row = validated
                                .work_rows()
                                .get(usize::try_from(*work_row).map_err(|_| {
                                    Error::new(
                                        ErrorCode::CorruptStorage,
                                        "resident row CREATE result work row exceeds usize",
                                    )
                                })?)
                                .ok_or_else(|| {
                                    Error::new(
                                        ErrorCode::CorruptStorage,
                                        "resident row CREATE result work row disappeared",
                                    )
                                })?;
                            let entity = row
                                .entities
                                .get(usize::from(entity_slot))
                                .ok_or_else(|| {
                                    Error::new(
                                        ErrorCode::CorruptStorage,
                                        "resident row CREATE result entity slot disappeared",
                                    )
                                })?;
                            match entity.kind {
                                EntityKind::Node => {
                                    let node = state
                                        .graph
                                        .node(NodeId(entity.target_id))
                                        .ok_or_else(|| {
                                            Error::new(
                                                ErrorCode::CorruptStorage,
                                                "resident row CREATE result node was not published",
                                            )
                                        })?;
                                    materialize_node(&state.graph, node.dense())
                                        .map(ResultValue::Node)
                                }
                                EntityKind::Relationship => {
                                    let edge = state
                                        .graph
                                        .edge(EdgeId(entity.target_id))
                                        .ok_or_else(|| {
                                            Error::new(
                                                ErrorCode::CorruptStorage,
                                                "resident row CREATE result relationship was not published",
                                            )
                                        })?;
                                    materialize_edge(&state.graph, edge.dense())
                                        .map(ResultValue::Relationship)
                                }
                            }
                        })
                        .collect::<Result<Vec<_>>>()?,
                    (
                        ResidentRowCreateProjectionSource::IntegerProperty { .. }
                        | ResidentRowCreateProjectionSource::AggregateInteger,
                        ResidentRowCreateContinuationColumn::Integer {
                            values, validity, ..
                        },
                    ) => values
                        .iter()
                        .zip(validity)
                        .map(|(value, valid)| {
                            ResultValue::Scalar(if *valid == 0 {
                                ScalarValue::Null
                            } else {
                                ScalarValue::Integer(*value)
                            })
                        })
                        .collect(),
                    _ => {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row CREATE continuation changed its validated output type",
                        ));
                    }
                };
            decoded.push(values);
        }
        (
            continuation
                .outputs
                .iter()
                .map(|output| output.name.clone())
                .collect::<Vec<_>>(),
            decoded,
            usize::try_from(relation.row_count).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident row CREATE result cardinality exceeds usize",
                )
            })?,
        )
    } else {
        (
            program
                .outputs
                .iter()
                .map(|output| output.name.clone())
                .collect::<Vec<_>>(),
            validated
                .columns()
                .iter()
                .map(|column| {
                    column
                        .values
                        .iter()
                        .cloned()
                        .map(ResultValue::Scalar)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
            validated.work_rows().len(),
        )
    };
    if decoded_columns
        .iter()
        .any(|values| values.len() != row_count)
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident row CREATE final columns have different cardinalities",
        ));
    }
    let schema = output_names
        .iter()
        .zip(&decoded_columns)
        .map(|(name, values)| (name.clone(), result_values_type(values)))
        .collect::<Vec<_>>();
    let mut batches = Vec::new();
    if !output_names.is_empty() {
        let batch_rows = context.max_batch_rows.max(1);
        for start in (0..row_count).step_by(batch_rows) {
            let end = start.saturating_add(batch_rows).min(row_count);
            batches.push(ResultBatch {
                row_count: end - start,
                columns: output_names
                    .iter()
                    .zip(&schema)
                    .zip(&decoded_columns)
                    .map(|((name, (_, value_type)), values)| ResultColumn {
                        name: name.clone(),
                        value_type: value_type.clone(),
                        values: values[start..end].to_vec(),
                    })
                    .collect(),
            });
        }
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_row_mutation_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentRowMutationPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if stream.is_some() {
        return Err(Error::internal(
            "resident row mutation cannot enter the read-only streaming API",
        ));
    }
    let request = &compiled.request;
    request.validate()?;
    if request.generation.project != context.project_id
        || request.generation.bookmark != context.bookmark
        || request.generation.graph_revision != context.graph.revision()
        || request.generation.layout_version != context.graph.layout_version()
        || request.generation.catalog_generation != context.binding_catalog.optimizer_generation()
        || request.read_layers != plan.read_layers
        || request.write_layer != plan.write_layer
        || request
            .program
            .property_names
            .iter()
            .zip(&request.program.property_tokens)
            .any(|(name, token)| context.binding_catalog.property(name) != *token)
        || request
            .program
            .label_names
            .iter()
            .zip(&request.program.label_tokens)
            .any(|(name, token)| context.binding_catalog.label(name) != *token)
        || request
            .match_merge_relationship
            .as_ref()
            .is_some_and(|program| {
                program
                    .relationship_type_names
                    .iter()
                    .zip(&program.relationship_type_tokens)
                    .any(|(name, token)| context.binding_catalog.relationship_type(name) != *token)
            })
        || request.create_body().is_some_and(|body| {
            body.program
                .property_names
                .iter()
                .zip(&body.program.property_tokens)
                .any(|(name, token)| context.binding_catalog.property(name) != *token)
                || body
                    .program
                    .label_names
                    .iter()
                    .zip(&body.program.label_tokens)
                    .any(|(name, token)| context.binding_catalog.label(name) != *token)
                || body
                    .program
                    .relationship_type_names
                    .iter()
                    .zip(&body.program.relationship_type_tokens)
                    .any(|(name, token)| context.binding_catalog.relationship_type(name) != *token)
        })
        || request.bound_relationship_merge_body().is_some_and(|body| {
            body.program
                .property_names
                .iter()
                .zip(&body.program.property_tokens)
                .any(|(name, token)| context.binding_catalog.property(name) != *token)
                || body
                    .program
                    .label_names
                    .iter()
                    .zip(&body.program.label_tokens)
                    .any(|(name, token)| context.binding_catalog.label(name) != *token)
                || body
                    .program
                    .relationship_type_names
                    .iter()
                    .zip(&body.program.relationship_type_tokens)
                    .any(|(name, token)| context.binding_catalog.relationship_type(name) != *token)
        })
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident row mutation compiler generation or catalog no longer matches the canonical statement",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned row-mutation backend does not own the requested immutable generation",
        ));
    }
    let raw = pinned.execute_row_mutation(request, &context.cancellation)?;
    let validated = raw.validate_for_publication(request, pinned.kind())?;
    check_execution(context)?;

    if let Some(generalized) = validated.match_merge_relationship() {
        return execute_resident_row_match_merge_relationship_plan(
            plan,
            request,
            generalized,
            context,
        );
    }
    if let Some(create) = validated.create() {
        return execute_resident_row_create_plan(plan, request, create, context);
    }
    if let Some(bound_relationship_merge) = validated.bound_relationship_merge() {
        return execute_resident_bound_relationship_merge_plan(
            plan,
            request,
            bound_relationship_merge,
            context,
        );
    }

    // Validate the complete immutable boundary and decode every output before interning one name
    // or constructing one canonical graph effect. Device failure can therefore never leak a
    // partial node, property, label, schema, or result batch.
    let read_dependencies = validated
        .read_dependencies()
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dense in &read_dependencies {
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident row mutation read set names a missing node",
            )
        })?;
        if node.revision() > context.graph.revision() {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident row mutation read set names a node from a future revision",
            ));
        }
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
    }
    let mut created_ids = BTreeSet::new();
    for target in validated.targets() {
        match (target.dense_row, target.created_by) {
            (Some(dense), None) => {
                let node = context.graph.node_dense(dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row mutation target names a missing dense node",
                    )
                })?;
                if node.id().0 != target.target_id || !read_dependencies.contains(&dense) {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row mutation existing target has the wrong stable identity or missing read dependency",
                    ));
                }
            }
            (None, Some(_)) => {
                if context.graph.contains_node_id(NodeId(target.target_id)) {
                    return Err(Error::new(
                        ErrorCode::TransactionConflict,
                        "resident row mutation created identity already exists",
                    ));
                }
                created_ids.insert(target.target_id);
            }
            _ => {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident row mutation target crossed immutable and statement-local identity",
                ));
            }
        }
    }

    let mut decoded_columns = Vec::with_capacity(validated.columns().len());
    for column in validated.columns() {
        let mut values = Vec::with_capacity(request.input.len());
        for row in 0..request.input.len() {
            let start = usize::try_from(column.offsets[row]).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident row mutation output offset exceeds usize",
                )
            })?;
            let end = usize::try_from(column.offsets[row + 1]).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident row mutation output end exceeds usize",
                )
            })?;
            let value = if column.validity[row] == 0 {
                ScalarValue::Null
            } else {
                let value = std::str::from_utf8(&column.bytes[start..end]).map_err(|_| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row mutation output slice is not UTF-8",
                    )
                })?;
                ScalarValue::String(Arc::from(value))
            };
            values.push(ResultValue::Scalar(value));
        }
        decoded_columns.push(values);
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    for intent in validated.intents() {
        match &intent.action {
            ResidentRowMutationIntentAction::CreateNode { labels, properties } => {
                if !created_ids.contains(&intent.target_id)
                    || state.graph.node(NodeId(intent.target_id)).is_some()
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row mutation CREATE intent reused a canonical identity",
                    ));
                }
                let mut resolved_labels = Vec::with_capacity(labels.len());
                for label in labels {
                    let name = request
                        .program
                        .label_names
                        .get(usize::from(*label))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident row mutation CREATE label name disappeared",
                            )
                        })?;
                    resolved_labels.push(intern_label(name, &mut state)?);
                }
                resolved_labels.sort_unstable();
                resolved_labels.dedup();
                let mut resolved_properties = Vec::with_capacity(properties.len());
                let mut unique_properties = BTreeSet::new();
                for property in properties {
                    if !unique_properties.insert(property.property_name) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row mutation CREATE intent duplicated a key property",
                        ));
                    }
                    let name = request
                        .program
                        .property_names
                        .get(usize::from(property.property_name))
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident row mutation CREATE property name disappeared",
                            )
                        })?;
                    let property_id = intern_property(name, &mut state)?;
                    if !matches!(property.value, ScalarValue::Null) {
                        resolved_properties.push((property_id, property.value.clone()));
                    }
                }
                validate_node_properties(context.graph, &resolved_properties)?;
                let node_id = NodeId(intent.target_id);
                apply_mutation(
                    &mut state,
                    GraphMutation::InsertNode(NodeInput {
                        id: node_id,
                        layer: request.write_layer,
                        revision: context.mutation_revision,
                        labels: resolved_labels,
                        properties: resolved_properties,
                    }),
                )?;
                state.next_node_id =
                    state
                        .next_node_id
                        .max(intent.target_id.checked_add(1).ok_or_else(|| {
                            Error::new(ErrorCode::ResultBudgetExceeded, "node ID space exhausted")
                        })?);
                state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
                state.stats.labels_added =
                    state.stats.labels_added.saturating_add(labels.len() as u64);
            }
            ResidentRowMutationIntentAction::SetProperty {
                property_name,
                value,
            } => {
                let node_id = NodeId(intent.target_id);
                if state.graph.node(node_id).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident row mutation SET target disappeared from the statement overlay",
                    ));
                }
                let name = request
                    .program
                    .property_names
                    .get(usize::from(*property_name))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident row mutation SET property name disappeared",
                        )
                    })?;
                let property = intern_property(name, &mut state)?;
                let target = PropertyMutationTarget::Node(node_id);
                target.validate(context.graph, property, value)?;
                apply_mutation(
                    &mut state,
                    target.mutation(property, value.clone(), context.mutation_revision),
                )?;
                state.stats.properties_set = state.stats.properties_set.saturating_add(1);
            }
        }
    }

    let schema = request
        .program
        .outputs
        .iter()
        .map(|output| (output.name.clone(), ColumnType::String))
        .collect::<Vec<_>>();
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..request.input.len()).step_by(batch_rows) {
        let end = start.saturating_add(batch_rows).min(request.input.len());
        batches.push(ResultBatch {
            row_count: end - start,
            columns: request
                .program
                .outputs
                .iter()
                .zip(&decoded_columns)
                .map(|(output, values)| ResultColumn {
                    name: output.name.clone(),
                    value_type: ColumnType::String,
                    values: values[start..end].to_vec(),
                })
                .collect(),
        });
    }

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_create_node_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentCreateNodePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if stream.is_some() {
        return Err(Error::internal(
            "resident CREATE execution cannot enter the read-only streaming API",
        ));
    }
    if compiled.requests.is_empty() {
        return Err(Error::internal(
            "resident CREATE plan lost its node operations",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident CREATE backend does not own the requested canonical snapshot",
        ));
    }

    // Dispatch and validate the complete batch before interning one name or constructing one
    // canonical mutation. A late device error can therefore never publish an earlier CREATE.
    let mut validated = Vec::with_capacity(compiled.requests.len());
    for request in &compiled.requests {
        check_execution(context)?;
        let raw = pinned.execute_create_node(request, &context.cancellation)?;
        validated.push(raw.validate_for_publication(request, pinned.kind())?);
    }
    check_execution(context)?;
    let intents = validated
        .into_iter()
        .map(crate::execution::ValidatedResidentCreateNode::into_intent)
        .collect::<Vec<_>>();

    // Cross-intent checks are also part of the atomic validation boundary. Even individually
    // valid receipts may not alias one stable identity within the same statement.
    let mut created_ids = BTreeSet::new();
    for intent in &intents {
        if !created_ids.insert(intent.node_id) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "validated resident CREATE batch reused one node identity",
            ));
        }
        if context.graph.contains_node_id(intent.node_id) {
            return Err(Error::new(
                ErrorCode::TransactionConflict,
                "validated resident CREATE identity already exists",
            ));
        }
    }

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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };

    struct CreateOverlayNode {
        node: ResultNode,
        properties: BTreeMap<u16, ScalarValue>,
    }

    let mut overlay = Vec::with_capacity(intents.len());
    for (request, intent) in compiled.requests.iter().zip(&intents) {
        let mut labels = Vec::with_capacity(intent.labels.len());
        for label in &intent.labels {
            let name = request
                .label_names
                .get(usize::from(*label))
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident CREATE label name disappeared",
                    )
                })?;
            labels.push(intern_label(name, &mut state)?);
        }
        labels.sort_unstable();
        labels.dedup();

        let mut properties = Vec::with_capacity(intent.properties.len());
        let mut overlay_properties = BTreeMap::new();
        for property in &intent.properties {
            let name = request
                .property_names
                .get(usize::from(property.property_name))
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident CREATE property name disappeared",
                    )
                })?;
            let property_id = intern_property(name, &mut state)?;
            if overlay_properties
                .insert(property.property_name, property.value.clone())
                .is_some()
            {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "validated resident CREATE intent duplicated a property",
                ));
            }
            // Cypher NULL removes/omits a canonical property, but the statement-local overlay
            // retains that exact device-produced NULL for `RETURN n.property`.
            if !matches!(property.value, ScalarValue::Null) {
                properties.push((property_id, property.value.clone()));
            }
        }
        validate_node_properties(context.graph, &properties)?;
        let revision = state.revision;
        apply_mutation(
            &mut state,
            GraphMutation::InsertNode(NodeInput {
                id: intent.node_id,
                layer: intent.layer,
                revision,
                labels,
                properties,
            }),
        )?;
        let dense = state
            .graph
            .node(intent.node_id)
            .ok_or_else(|| Error::internal("resident CREATE overlay lost its inserted node"))?
            .dense();
        overlay.push(CreateOverlayNode {
            node: materialize_node(&state.graph, dense)?,
            properties: overlay_properties,
        });
        state.next_node_id = state
            .next_node_id
            .max(intent.node_id.0.checked_add(1).ok_or_else(|| {
                Error::new(ErrorCode::ResultBudgetExceeded, "node ID space exhausted")
            })?);
        state.stats.nodes_created = state.stats.nodes_created.saturating_add(1);
        state.stats.labels_added = state
            .stats
            .labels_added
            .saturating_add(intent.labels.len() as u64);
    }
    if state.next_node_id != compiled.next_node_id {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident CREATE stable-ID cursor differs from its compiled batch",
        ));
    }

    let mut schema = Vec::with_capacity(compiled.outputs.len());
    let mut columns = Vec::with_capacity(compiled.outputs.len());
    for output in &compiled.outputs {
        let value = match output.source {
            ResidentCreateOverlaySource::Node { request } => overlay
                .get(request)
                .map(|created| ResultValue::Node(created.node.clone()))
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident CREATE overlay output names an absent node intent",
                    )
                })?,
            ResidentCreateOverlaySource::Property {
                request,
                property_name,
            } => {
                let created = overlay.get(request).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident CREATE overlay property names an absent node intent",
                    )
                })?;
                let value = property_name
                    .and_then(|property_name| created.properties.get(&property_name).cloned())
                    .unwrap_or(ScalarValue::Null);
                ResultValue::from_property(value)?
            }
        };
        let value_type = value.column_type();
        schema.push((output.name.clone(), value_type.clone()));
        columns.push(ResultColumn {
            name: output.name.clone(),
            value_type,
            values: vec![value],
        });
    }
    let batches = if columns.is_empty() {
        Vec::new()
    } else {
        vec![ResultBatch {
            row_count: 1,
            columns,
        }]
    };

    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn resident_delete_dependencies(
    plan: &PhysicalPlan,
    validated: &ValidatedResidentDeleteResult,
    context: &ExecutionContext<'_>,
) -> Result<TransactionDependencies> {
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dependency in validated.read_dependencies() {
        match dependency {
            ResidentMutationReadDependency::Node(dense) => {
                let node = context.graph.node_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident DELETE read set contains a missing node",
                    )
                })?;
                dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
            }
            ResidentMutationReadDependency::Relationship(dense) => {
                let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident DELETE read set contains a missing relationship",
                    )
                })?;
                dependencies
                    .entities
                    .insert(EntityDependency::Relationship(edge.id()), edge.revision());
            }
        }
    }
    Ok(dependencies)
}

pub(super) fn resident_delete_relation_to_result(
    relation: &ResidentDeleteFinalRelation,
    request: &ResidentDeleteRequest,
    catalog: &crate::graph::NameCatalog,
    bookmark: Bookmark,
    statistics: StatementStats,
    max_batch_rows: usize,
) -> Result<QueryResult> {
    let continuation = request.continuation.as_ref().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident DELETE final relation has no compiled continuation",
        )
    })?;
    if relation.row_count != relation.values.len() || relation.row_count != relation.validity.len()
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident DELETE final relation is misaligned",
        ));
    }
    let value_type = match continuation.output.source {
        ResidentDeleteOutputSource::Integer(_) => {
            if relation.validity.iter().any(|valid| *valid != 0) {
                ColumnType::Integer
            } else {
                ColumnType::Null
            }
        }
        ResidentDeleteOutputSource::RelationshipType(_) => {
            if relation.validity.iter().any(|valid| *valid != 0) {
                ColumnType::String
            } else {
                ColumnType::Null
            }
        }
        ResidentDeleteOutputSource::NullEntity(_) => ColumnType::Null,
    };
    let schema = vec![(continuation.output.name.clone(), value_type.clone())];
    let mut batches = Vec::new();
    let batch_rows = max_batch_rows.max(1);
    for start in (0..relation.row_count).step_by(batch_rows) {
        let end = start.saturating_add(batch_rows).min(relation.row_count);
        let values = relation.values[start..end]
            .iter()
            .copied()
            .zip(&relation.validity[start..end])
            .map(|(value, valid)| -> Result<ResultValue> {
                Ok(match continuation.output.source {
                ResidentDeleteOutputSource::Integer(_) if *valid != 0 => {
                    ResultValue::Scalar(ScalarValue::Integer(value))
                }
                ResidentDeleteOutputSource::RelationshipType(_) if *valid != 0 => {
                    let relationship_type = RelationshipTypeId(value as u64);
                    let name = catalog.relationship_type_name(relationship_type).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident DELETE returned a relationship type outside the pinned catalog",
                        )
                    })?;
                    ResultValue::Scalar(ScalarValue::String(Arc::from(name)))
                }
                ResidentDeleteOutputSource::Integer(_)
                | ResidentDeleteOutputSource::RelationshipType(_)
                | ResidentDeleteOutputSource::NullEntity(_) => {
                    ResultValue::Scalar(ScalarValue::Null)
                }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        batches.push(ResultBatch {
            row_count: end - start,
            columns: vec![ResultColumn {
                name: continuation.output.name.clone(),
                value_type: value_type.clone(),
                values,
            }],
        });
    }
    Ok(QueryResult {
        schema,
        batches,
        bookmark,
        statistics,
        truncated: false,
    })
}

pub(super) fn execute_resident_delete_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentDeletePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if stream.is_some() {
        return Err(Error::internal(
            "resident DELETE execution cannot enter the read-only streaming API",
        ));
    }
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned resident DELETE backend does not own the requested immutable generation",
        ));
    }
    check_execution(context)?;
    let raw = pinned.execute_delete_pipeline(&compiled.request, &context.cancellation)?;
    let validated = raw.validate_for_publication(&compiled.request, pinned.kind())?;
    let dependencies = resident_delete_dependencies(plan, &validated, context)?;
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    for intent in validated.intents() {
        if intent.origin == ResidentDeleteIntentOrigin::DetachIncident {
            // This backend-authored row proves complete DETACH expansion. The canonical
            // DeleteNode(detach=true) frame remains the one mutation that removes it.
            continue;
        }
        let command = compiled
            .request
            .commands
            .get(intent.command as usize)
            .ok_or_else(|| Error::internal("validated resident DELETE command disappeared"))?;
        match intent.target_kind {
            EntityKind::Relationship => {
                let edge = EdgeId(intent.target_id);
                if state.graph.edge(edge).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident DELETE relationship target disappeared",
                    ));
                }
                apply_mutation(
                    &mut state,
                    GraphMutation::DeleteEdge {
                        edge,
                        revision: context.mutation_revision,
                    },
                )?;
                state.stats.relationships_deleted =
                    state.stats.relationships_deleted.saturating_add(1);
            }
            EntityKind::Node => {
                let node = NodeId(intent.target_id);
                if state.graph.node(node).is_none() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident DELETE node target disappeared",
                    ));
                }
                apply_mutation(
                    &mut state,
                    GraphMutation::DeleteNode {
                        node,
                        detach: command.detach,
                        revision: context.mutation_revision,
                    },
                )
                .map_err(|error| {
                    if !command.detach
                        && error.code == ErrorCode::QueryType
                        && error.message == "node still has relationships"
                    {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "backend authorized an ordinary DELETE for a connected node",
                        )
                    } else {
                        error
                    }
                })?;
                state.stats.nodes_deleted = state.stats.nodes_deleted.saturating_add(1);
            }
        }
    }
    let result = match validated.final_relation() {
        Some(relation) => resident_delete_relation_to_result(
            relation,
            &compiled.request,
            context.binding_catalog,
            context.bookmark,
            state.stats,
            context.max_batch_rows,
        )?,
        None => QueryResult {
            schema: Vec::new(),
            batches: Vec::new(),
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        },
    };
    Ok(ExecutionOutput {
        result,
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_mutation_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentMutationPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if stream.is_some() {
        return Err(Error::internal(
            "resident mutation execution cannot enter the read-only streaming API",
        ));
    }
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned resident mutation backend does not own the requested immutable generation",
        ));
    }
    check_execution(context)?;
    let mut resident = pinned.execute_node_pipeline(&compiled.request, &context.cancellation)?;
    let raw = resident.mutation.take().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation pipeline omitted its raw mutation result",
        )
    })?;

    // Raw intents are deliberately inaccessible until this consumes and validates every receipt
    // against the exact request and selected backend completion class.
    let validated = raw.validate_for_publication(&compiled.request, pinned.kind())?;
    let dependencies = validate_resident_mutation_boundary(
        plan,
        &compiled.request,
        &resident,
        &validated,
        context,
    )?;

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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    let program = compiled.request.mutation.as_ref().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "validated resident mutation request lost its mutation program",
        )
    })?;
    for intent in validated.intents() {
        publish_resident_mutation_intent(intent, program, &mut state, context)?;
    }

    let result = if let Some(relation) = validated.final_relation() {
        resident_mutation_relation_to_result(relation, program, &state.graph, context, state.stats)?
    } else {
        QueryResult {
            schema: Vec::new(),
            batches: Vec::new(),
            bookmark: context.bookmark,
            statistics: state.stats,
            truncated: false,
        }
    };

    Ok(ExecutionOutput {
        result,
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn resident_mutation_relation_to_result(
    relation: &crate::execution::ResidentMutationFinalRelation,
    program: &crate::execution::ResidentMutationProgram,
    graph: &GraphReadView<'_>,
    context: &ExecutionContext<'_>,
    statistics: StatementStats,
) -> Result<QueryResult> {
    let continuation = program.continuation.as_ref().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation final relation has no compiled continuation",
        )
    })?;
    let mut rows = (0..relation.row_count)
        .map(|_| Row::new())
        .collect::<Vec<_>>();
    for (column, output) in relation.columns.iter().zip(&continuation.outputs) {
        match column {
            crate::execution::ResidentMutationRelationColumn::Entity { source, dense_rows } => {
                let node = matches!(source, ResidentEntityBinding::Node(_));
                for (row, dense) in rows.iter_mut().zip(dense_rows) {
                    let value = if *dense == crate::execution::RESIDENT_NULL_ROW {
                        BindingValue::Null
                    } else if node {
                        BindingValue::Node(*dense)
                    } else {
                        BindingValue::Relationship(*dense)
                    };
                    row.insert(output.name.clone(), value);
                }
            }
            crate::execution::ResidentMutationRelationColumn::Integer {
                values, validity, ..
            } => {
                for ((row, value), valid) in rows.iter_mut().zip(values).zip(validity) {
                    let scalar = if matches!(
                        output.source,
                        crate::execution::ResidentMutationProjectionSource::PropertyIsNotNull(_)
                    ) {
                        ScalarValue::Boolean(*value != 0)
                    } else {
                        ScalarValue::Integer(*value)
                    };
                    row.insert(
                        output.name.clone(),
                        if *valid == 0 {
                            BindingValue::Null
                        } else {
                            BindingValue::Value(ResultValue::Scalar(scalar))
                        },
                    );
                }
            }
            crate::execution::ResidentMutationRelationColumn::Value { values, .. } => {
                for (row, value) in rows.iter_mut().zip(values) {
                    row.insert(
                        output.name.clone(),
                        BindingValue::Value(decode_resident_quantifier_value(value.clone())?),
                    );
                }
            }
        }
    }
    let columns = continuation
        .outputs
        .iter()
        .map(|output| output.name.clone())
        .collect::<Vec<_>>();
    rows_to_result(
        &rows,
        &columns,
        graph,
        context.bookmark,
        statistics,
        context.max_batch_rows,
        None,
    )
}

pub(super) fn validate_resident_mutation_boundary(
    plan: &PhysicalPlan,
    request: &ResidentNodePipelineRequest,
    resident: &ResidentNodePipelineResult,
    validated: &ValidatedResidentMutationBatch,
    context: &ExecutionContext<'_>,
) -> Result<TransactionDependencies> {
    let program = request.mutation.as_ref().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation result has no mutation program",
        )
    })?;
    let selected_rows = validated
        .receipts()
        .iter()
        .find(|receipt| receipt.obligation == program.selection_obligation)
        .ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "validated resident mutation batch lost its selection receipt",
            )
        })?
        .output_cardinality;
    let selected_rows = usize::try_from(selected_rows).map_err(|_| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation selected-row cardinality exceeds usize",
        )
    })?;
    let row_count = resident.start_rows.len();
    let expansion_count = request.expansion_steps().count();
    let relationship_count = request.relationship_column_count();
    let node_columns_valid = if expansion_count == 0 {
        resident.end_rows.is_empty() && resident.intermediate_node_rows.is_empty()
    } else {
        resident.end_rows.len() == row_count
            && resident.intermediate_node_rows.len() == expansion_count - 1
            && resident
                .intermediate_node_rows
                .iter()
                .all(|column| column.len() == row_count)
    };
    let relationship_columns_valid = if relationship_count == 0 {
        resident.edge_rows.is_empty() && resident.intermediate_edge_rows.is_empty()
    } else {
        resident.edge_rows.len() == row_count
            && resident.intermediate_edge_rows.len() == relationship_count - 1
            && resident
                .intermediate_edge_rows
                .iter()
                .all(|column| column.len() == row_count)
    };
    if selected_rows != row_count
        || row_count > request.max_output_rows
        || !node_columns_valid
        || !relationship_columns_valid
        || !resident.integer_columns.is_empty()
        || !resident.boolean_columns.is_empty()
        || !resident.value_left_indices.is_empty()
        || !resident.value_right_indices.is_empty()
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation pipeline returned an inconsistent selected-row boundary",
        ));
    }

    if program.continuation.is_some() {
        let relation = validated.final_relation().ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident mutation continuation omitted its final relation",
            )
        })?;
        for column in &relation.columns {
            let crate::execution::ResidentMutationRelationColumn::Entity { source, dense_rows } =
                column
            else {
                continue;
            };
            let domain = (0..row_count)
                .map(|source_row| {
                    resident_mutation_binding_dense(resident, request, *source, source_row)
                })
                .collect::<Result<BTreeSet<_>>>()?;
            for dense in dense_rows {
                if *dense == crate::execution::RESIDENT_NULL_ROW || !domain.contains(dense) {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation final entity is outside its selected binding domain",
                    ));
                }
                let valid = match source {
                    ResidentEntityBinding::Node(_) => context.graph.node_dense(*dense).is_some(),
                    ResidentEntityBinding::Relationship(_) => {
                        context.graph.edge_dense(*dense).is_some()
                    }
                };
                if !valid {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation final relation contains an invalid dense entity ID",
                    ));
                }
            }
        }
    }

    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    if program.continuation.is_some() {
        let mut dependency_nodes = BTreeSet::new();
        let mut dependency_relationships = BTreeSet::new();
        for dependency in validated.read_dependencies() {
            match dependency {
                ResidentMutationReadDependency::Node(dense) => {
                    let node = context.graph.node_dense(*dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation read set names a missing node",
                        )
                    })?;
                    if node.revision() > context.graph.revision() {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation read set names a node from a future revision",
                        ));
                    }
                    dependency_nodes.insert(*dense);
                    dependencies
                        .entities
                        .insert(EntityDependency::Node(node.id()), node.revision());
                }
                ResidentMutationReadDependency::Relationship(dense) => {
                    let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation read set names a missing relationship",
                        )
                    })?;
                    if edge.revision() > context.graph.revision() {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation read set names a relationship from a future revision",
                        ));
                    }
                    dependency_relationships.insert(*dense);
                    dependencies
                        .entities
                        .insert(EntityDependency::Relationship(edge.id()), edge.revision());
                }
            }
        }
        for dense in resident
            .start_rows
            .iter()
            .chain(resident.intermediate_node_rows.iter().flatten())
            .chain(&resident.end_rows)
        {
            if *dense != crate::execution::RESIDENT_NULL_ROW && !dependency_nodes.contains(dense) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident mutation read set omitted a selected node",
                ));
            }
        }
        for dense in resident
            .intermediate_edge_rows
            .iter()
            .flatten()
            .chain(&resident.edge_rows)
        {
            if *dense != crate::execution::RESIDENT_NULL_ROW
                && !dependency_relationships.contains(dense)
            {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident mutation read set omitted a selected relationship",
                ));
            }
        }
    } else {
        let node_columns = std::iter::once(resident.start_rows.as_slice())
            .chain(resident.intermediate_node_rows.iter().map(Vec::as_slice))
            .chain(std::iter::once(resident.end_rows.as_slice()));
        for column in node_columns {
            for dense in column {
                if *dense == crate::execution::RESIDENT_NULL_ROW {
                    continue;
                }
                let node = context.graph.node_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation selected a missing node",
                    )
                })?;
                if node.revision() > context.graph.revision() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation selected a node from a future revision",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
            }
        }
        let edge_columns = resident
            .intermediate_edge_rows
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(resident.edge_rows.as_slice()));
        for column in edge_columns {
            for dense in column {
                if *dense == crate::execution::RESIDENT_NULL_ROW {
                    continue;
                }
                let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation selected a missing relationship",
                    )
                })?;
                if edge.revision() > context.graph.revision() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation selected a relationship from a future revision",
                    ));
                }
                dependencies
                    .entities
                    .insert(EntityDependency::Relationship(edge.id()), edge.revision());
            }
        }
    }

    // Independently reconstruct only target identity from the receipted selected-row columns.
    // The validated batch exposes effectful actions only; absence at a non-null row/command is a
    // backend-receipted no-op, never a host membership decision.
    let mut intents = validated.intents().iter().peekable();
    for source_row in 0..row_count {
        let source_row_u32 = u32::try_from(source_row).map_err(|_| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident mutation source-row index exceeds u32",
            )
        })?;
        for (command_index, command) in program.commands.iter().enumerate() {
            let binding = resident_mutation_operation_target(&command.operation);
            let dense = resident_mutation_binding_dense(resident, request, binding, source_row)?;
            let command_index_u16 = u16::try_from(command_index).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident mutation command index exceeds u16",
                )
            })?;
            let key = (source_row_u32, command_index_u16);
            let next_key = intents
                .peek()
                .map(|intent| (intent.source_row, intent.command));
            if next_key.is_some_and(|next| next < key) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident mutation effect intent is not aligned in row-major order",
                ));
            }
            if dense == crate::execution::RESIDENT_NULL_ROW {
                if next_key == Some(key) {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "resident mutation emitted an effect for a null selected target",
                    ));
                }
                continue;
            }
            if next_key != Some(key) {
                continue;
            }
            let intent = intents
                .next()
                .ok_or_else(|| Error::internal("peeked resident mutation effect disappeared"))?;
            let target = match binding {
                ResidentEntityBinding::Node(_) => {
                    if intent.target_kind != EntityKind::Node {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation node binding produced a relationship target",
                        ));
                    }
                    let node = context.graph.node_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation target node does not exist",
                        )
                    })?;
                    if node.id().0 != intent.target_id {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation target node differs from its selected-row binding",
                        ));
                    }
                    EntityDependency::Node(node.id())
                }
                ResidentEntityBinding::Relationship(_) => {
                    if intent.target_kind != EntityKind::Relationship {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation relationship binding produced a node target",
                        ));
                    }
                    let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation target relationship does not exist",
                        )
                    })?;
                    if edge.id().0 != intent.target_id {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation target relationship differs from its selected-row binding",
                        ));
                    }
                    EntityDependency::Relationship(edge.id())
                }
            };
            dependencies.write_targets.insert(target);
        }
    }
    if intents.next().is_some() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation emitted an intent for a null or absent selected target",
        ));
    }
    Ok(dependencies)
}

pub(super) fn resident_mutation_operation_target(
    operation: &ResidentMutationOperation,
) -> ResidentEntityBinding {
    match operation {
        ResidentMutationOperation::SetProperty { target, .. }
        | ResidentMutationOperation::MergeProperties { target, .. }
        | ResidentMutationOperation::ReplaceProperties { target, .. }
        | ResidentMutationOperation::RemoveProperty { target, .. } => *target,
        ResidentMutationOperation::AddLabels { target, .. }
        | ResidentMutationOperation::RemoveLabels { target, .. } => {
            ResidentEntityBinding::Node(*target)
        }
    }
}

pub(super) fn resident_mutation_binding_dense(
    resident: &ResidentNodePipelineResult,
    request: &ResidentNodePipelineRequest,
    binding: ResidentEntityBinding,
    source_row: usize,
) -> Result<u32> {
    let rows = match binding {
        ResidentEntityBinding::Node(binding) => resident_node_rows(resident, binding)?,
        ResidentEntityBinding::Relationship(index) => {
            let index = index as usize;
            let count = request.relationship_column_count();
            if index >= count {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident mutation relationship binding is outside the selected row",
                ));
            }
            if index + 1 == count {
                resident.edge_rows.as_slice()
            } else {
                resident
                    .intermediate_edge_rows
                    .get(index)
                    .map(Vec::as_slice)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "resident mutation omitted an intermediate relationship binding",
                        )
                    })?
            }
        }
    };
    rows.get(source_row).copied().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "resident mutation binding is not aligned with its source row",
        )
    })
}

pub(super) fn publish_resident_mutation_intent(
    intent: &ResidentMutationIntent,
    program: &crate::execution::ResidentMutationProgram,
    state: &mut ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<()> {
    if !intent.effectful {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident mutation batch exposed a no-op attempt",
        ));
    }
    let target = match intent.target_kind {
        EntityKind::Node => {
            let node = NodeId(intent.target_id);
            if state.graph.node(node).is_none() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "validated resident mutation target node disappeared",
                ));
            }
            PropertyMutationTarget::Node(node)
        }
        EntityKind::Relationship => {
            let edge = EdgeId(intent.target_id);
            if state.graph.edge(edge).is_none() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "validated resident mutation target relationship disappeared",
                ));
            }
            PropertyMutationTarget::Relationship(edge)
        }
    };
    match &intent.action {
        ResidentMutationIntentAction::SetProperty {
            property_name,
            value,
        } => {
            let name = resident_mutation_property_name(program, *property_name)?;
            let property = intern_property(name, state)?;
            target.validate(context.graph, property, value)?;
            apply_mutation(
                state,
                target.mutation(property, value.clone(), state.revision),
            )?;
            state.stats.properties_set = state.stats.properties_set.saturating_add(1);
        }
        ResidentMutationIntentAction::MergeProperties { entries }
        | ResidentMutationIntentAction::ReplaceProperties { entries } => {
            let replace = matches!(
                intent.action,
                ResidentMutationIntentAction::ReplaceProperties { .. }
            );
            let mut updates = Vec::with_capacity(entries.len());
            let mut supplied = BTreeSet::new();
            for entry in entries {
                let name = resident_mutation_property_name(program, entry.property_name)?;
                let property = intern_property(name, state)?;
                target.validate(context.graph, property, &entry.value)?;
                supplied.insert(property);
                updates.push((property, entry.value.clone()));
            }
            if replace {
                for (property, _) in target.properties(state)? {
                    if !supplied.contains(&property) {
                        updates.push((property, ScalarValue::Null));
                    }
                }
            }
            for (property, value) in updates {
                apply_mutation(state, target.mutation(property, value, state.revision))?;
                state.stats.properties_set = state.stats.properties_set.saturating_add(1);
            }
        }
        ResidentMutationIntentAction::RemoveProperty { property_name } => {
            let name = resident_mutation_property_name(program, *property_name)?;
            let expected = program
                .property_tokens
                .get(*property_name as usize)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "backend claimed an effect for an unknown property token",
                    )
                })?;
            let property = state.graph.property(name).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "effectful resident property removal lost its canonical token",
                )
            })?;
            if property != expected {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "effectful resident property removal resolved a different canonical token",
                ));
            }
            apply_mutation(
                state,
                target.mutation(property, ScalarValue::Null, state.revision),
            )?;
            state.stats.properties_set = state.stats.properties_set.saturating_add(1);
        }
        ResidentMutationIntentAction::AddLabels { labels } => {
            let PropertyMutationTarget::Node(node) = target else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident label mutation targeted a relationship",
                ));
            };
            let mut resolved = Vec::with_capacity(labels.len());
            for label in labels {
                resolved.push(intern_label(
                    resident_mutation_label_name(program, *label)?,
                    state,
                )?);
            }
            resolved.sort_unstable();
            resolved.dedup();
            if resolved.is_empty() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "effectful resident label-add intent has no labels",
                ));
            }
            let added = resolved.len();
            apply_mutation(
                state,
                GraphMutation::AddNodeLabels {
                    node,
                    labels: resolved,
                    revision: state.revision,
                },
            )?;
            state.stats.labels_added = state
                .stats
                .labels_added
                .saturating_add(u64::try_from(added).unwrap_or(u64::MAX));
        }
        ResidentMutationIntentAction::RemoveLabels { labels } => {
            let PropertyMutationTarget::Node(node) = target else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident label mutation targeted a relationship",
                ));
            };
            let mut resolved = labels
                .iter()
                .map(|label| resident_mutation_label_name(program, *label))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .map(|name| {
                    state.graph.label(name).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "backend claimed an effect for an unknown label token",
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            resolved.sort_unstable();
            resolved.dedup();
            if resolved.is_empty() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "effectful resident label-remove intent has no labels",
                ));
            }
            let removed = resolved.len();
            apply_mutation(
                state,
                GraphMutation::RemoveNodeLabels {
                    node,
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
    Ok(())
}

pub(super) fn resident_mutation_property_name(
    program: &crate::execution::ResidentMutationProgram,
    index: u16,
) -> Result<&str> {
    program
        .property_names
        .get(index as usize)
        .map(String::as_str)
        .ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident mutation intent referenced an absent property name",
            )
        })
}

pub(super) fn resident_mutation_label_name(
    program: &crate::execution::ResidentMutationProgram,
    index: u16,
) -> Result<&str> {
    program
        .label_names
        .get(index as usize)
        .map(String::as_str)
        .ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident mutation intent referenced an absent label name",
            )
        })
}

pub(super) fn resident_node_rows(
    result: &crate::execution::ResidentNodePipelineResult,
    binding: crate::execution::ResidentNodeBinding,
) -> Result<&[u32]> {
    match binding {
        crate::execution::ResidentNodeBinding::Start => Ok(&result.start_rows),
        crate::execution::ResidentNodeBinding::Intermediate(index) => result
            .intermediate_node_rows
            .get(index as usize)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident node pipeline omitted an intermediate node binding",
                )
            }),
        crate::execution::ResidentNodeBinding::End => Ok(&result.end_rows),
    }
}

/// Execute one sealed pattern-comprehension command. Native publication owns the correlated scan,
/// traversal, OPTIONAL parent coverage, and path identity; host work begins only after immutable
/// generation and ordered receipts validate, and is limited to grouping and ordinary entity/value
/// serialization at the result edge.
pub(super) fn execute_resident_pattern_comprehension_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPatternComprehensionPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let request = &compiled.request;
    if !resident_catalog_matches_canonical(context)
        || request.project != context.project_id
        || request.expected_bookmark != context.bookmark
        || request.expected_graph_revision != context.graph.revision()
        || request.expected_layout_version != context.graph.layout_version()
        || request.expected_node_slots != context.graph.node_slot_count()
        || request.expected_edge_slots != context.graph.edge_slot_count()
        || request.layers != plan.read_layers
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident pattern-comprehension generation no longer matches the canonical statement",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if !pinned.supports_native_variable_path()
        || pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend does not own the requested native pattern-comprehension generation",
        ));
    }
    check_execution(context)?;
    let validated = pinned
        .execute_variable_path(request, &context.cancellation)?
        .validate_for_publication(request, pinned.kind())?;
    check_execution(context)?;

    let mut publications =
        BTreeMap::<u32, Vec<&crate::execution::ResidentVariablePathPublicationRow>>::new();
    for publication in validated.rows() {
        publications
            .entry(publication.parent_row)
            .or_default()
            .push(publication);
    }

    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for publication in validated.rows() {
        record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
    }

    let mut rows = Vec::new();
    let output_names = match &compiled.projection {
        CompiledResidentPatternComprehensionProjection::ParentLists { output_name, item } => {
            let parent_count = usize::try_from(validated.input_cardinality()).map_err(|_| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "pattern-comprehension parent cardinality exceeds addressable memory",
                )
            })?;
            if parent_count > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "pattern-comprehension parent cardinality exceeds the result row budget",
                ));
            }
            rows.reserve(parent_count);
            for parent in 0..parent_count {
                check_execution(context)?;
                let parent = u32::try_from(parent).map_err(|_| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated pattern-comprehension parent exceeds the publication ABI",
                    )
                })?;
                let parent_publications = publications.get(&parent).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated OPTIONAL pattern comprehension omitted a retained parent",
                    )
                })?;
                let mut values = Vec::new();
                for publication in parent_publications {
                    if let Some(path) = publication.path.as_ref() {
                        values.push(render_pattern_comprehension_item(item, path, context)?);
                    }
                }
                let mut row = Row::new();
                row.insert(output_name.clone(), BindingValue::List(values.into()));
                rows.push(row);
            }
            vec![output_name.clone()]
        }
        CompiledResidentPatternComprehensionProjection::IdenticalOutgoingPathGroups {
            list_output_name,
            count_output_name,
        } => {
            if publications.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "pattern-comprehension group cardinality exceeds the result row budget",
                ));
            }
            rows.reserve(publications.len());
            for parent_publications in publications.values() {
                check_execution(context)?;
                let mut paths = Vec::with_capacity(parent_publications.len());
                for publication in parent_publications {
                    let path = publication.path.as_ref().ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "mandatory grouped pattern comprehension published a null path",
                        )
                    })?;
                    paths.push(BindingValue::Path {
                        nodes: path.nodes.clone(),
                        relationships: path.relationships.clone(),
                    });
                }
                if paths.is_empty() {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "grouped pattern comprehension published an empty mandatory group",
                    ));
                }
                let count = i64::try_from(paths.len()).map_err(|_| {
                    Error::new(
                        ErrorCode::ResultBudgetExceeded,
                        "pattern-comprehension group count exceeds INTEGER",
                    )
                })?;
                let mut row = Row::new();
                row.insert(list_output_name.clone(), BindingValue::List(paths.into()));
                row.insert(
                    count_output_name.clone(),
                    BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(count))),
                );
                rows.push(row);
            }
            vec![list_output_name.clone(), count_output_name.clone()]
        }
        CompiledResidentPatternComprehensionProjection::GroupedVariablePathLists {
            list_output_name,
            count_output_name,
        } => {
            let crate::execution::ResidentVariablePathFinalRelation::GroupedPathLists(groups) =
                validated.final_relation()
            else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "grouped pattern comprehension omitted its sealed backend relation",
                ));
            };
            if groups.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "grouped pattern-comprehension cardinality exceeds the result row budget",
                ));
            }
            rows.reserve(groups.len());
            for group in groups {
                check_execution(context)?;
                let count = i64::try_from(group.parent_count).map_err(|_| {
                    Error::new(
                        ErrorCode::ResultBudgetExceeded,
                        "grouped pattern-comprehension count exceeds INTEGER",
                    )
                })?;
                let paths = group
                    .paths
                    .iter()
                    .map(|path| BindingValue::Path {
                        nodes: path.nodes.clone(),
                        relationships: path.relationships.clone(),
                    })
                    .collect();
                let mut row = Row::new();
                row.insert(list_output_name.clone(), BindingValue::List(paths));
                row.insert(
                    count_output_name.clone(),
                    BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(count))),
                );
                rows.push(row);
            }
            vec![list_output_name.clone(), count_output_name.clone()]
        }
        CompiledResidentPatternComprehensionProjection::PathNodeOutgoingLabelCounts {
            node_output_name,
            list_output_name,
        } => {
            let crate::execution::ResidentVariablePathFinalRelation::PathNodeLabelCounts(
                count_rows,
            ) = validated.final_relation()
            else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "nested pattern comprehension omitted its sealed node-count relation",
                ));
            };
            if count_rows.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "nested pattern-comprehension result exceeds the row budget",
                ));
            }
            rows.reserve(count_rows.len());
            for count_row in count_rows {
                let publication = validated
                    .rows()
                    .get(count_row.publication as usize)
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "nested pattern-comprehension count names a foreign publication",
                        )
                    })?;
                let mut row = Row::new();
                row.insert(
                    node_output_name.clone(),
                    BindingValue::Node(publication.start),
                );
                row.insert(
                    list_output_name.clone(),
                    BindingValue::List(
                        count_row
                            .counts
                            .iter()
                            .map(|count| {
                                i64::try_from(*count)
                                    .map(|count| {
                                        BindingValue::Value(ResultValue::Scalar(
                                            ScalarValue::Integer(count),
                                        ))
                                    })
                                    .map_err(|_| {
                                        Error::new(
                                            ErrorCode::CorruptStorage,
                                            "nested pattern-comprehension count exceeds INTEGER",
                                        )
                                    })
                            })
                            .collect::<Result<Vec<_>>>()?
                            .into(),
                    ),
                );
                rows.push(row);
            }
            vec![node_output_name.clone(), list_output_name.clone()]
        }
        CompiledResidentPatternComprehensionProjection::OrderedParentPathLists { output_name } => {
            let crate::execution::ResidentVariablePathFinalRelation::OrderedParentPathLists(
                parent_lists,
            ) = validated.final_relation()
            else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "ordered pattern comprehension omitted its sealed parent-list relation",
                ));
            };
            if parent_lists.len() > context.max_result_rows {
                return Err(Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "ordered pattern-comprehension result exceeds the row budget",
                ));
            }
            rows.reserve(parent_lists.len());
            for parent in parent_lists {
                let paths = parent
                    .publications
                    .iter()
                    .map(|publication| {
                        validated
                            .rows()
                            .get(*publication as usize)
                            .and_then(|publication| publication.path.as_ref())
                            .map(|path| BindingValue::Path {
                                nodes: path.nodes.clone(),
                                relationships: path.relationships.clone(),
                            })
                            .ok_or_else(|| {
                                Error::new(
                                    ErrorCode::CorruptStorage,
                                    "ordered pattern-comprehension list names a null or foreign path",
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut row = Row::new();
                row.insert(output_name.clone(), BindingValue::List(paths.into()));
                rows.push(row);
            }
            vec![output_name.clone()]
        }
    };

    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

/// Execute one complete variable-length path command and publish only after the selected backend
/// proves the immutable scan, every traversal segment, and final result boundary. Canonical
/// property decoding happens at the ordinary result edge; path discovery and uniqueness never
/// return to the generic host executor.
pub(super) fn execute_resident_variable_path_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentVariablePathPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if !pinned.supports_native_variable_path()
        || pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend does not own the requested native variable-path generation",
        ));
    }
    check_execution(context)?;
    let validated = pinned
        .execute_variable_path(&compiled.request, &context.cancellation)?
        .validate_for_publication(&compiled.request, pinned.kind())?;
    check_execution(context)?;

    let graph = GraphReadView::new(context.graph);
    let (path_count_output, sealed_bound_count_output) = match compiled.outputs.as_slice() {
        [CompiledResidentVariablePathOutput::CountRelationships { name }] => {
            (Some(name.as_str()), None)
        }
        [CompiledResidentVariablePathOutput::CountBoundUndirectedRelationshipPaths {
            name,
            ..
        }] => (None, Some(name.as_str())),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::CountRelationships { .. }
                        | CompiledResidentVariablePathOutput::CountBoundUndirectedRelationshipPaths {
                            ..
                        }
                )
            }) =>
        {
            return Err(Error::internal(
                "resident variable-path relationship count escaped its exact singleton output profile",
            ));
        }
        _ => (None, None),
    };
    let path_equality_output = match compiled.outputs.as_slice() {
        [CompiledResidentVariablePathOutput::PathEquality { name }] => Some(name.as_str()),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::PathEquality { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "resident independent path equality escaped its exact singleton output profile",
            ));
        }
        _ => None,
    };
    let final_nodes_output = match compiled.outputs.as_slice() {
        [CompiledResidentVariablePathOutput::FinalNodes { name }] => Some(name.as_str()),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalNodes { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed variable-path node relation escaped its singleton output profile",
            ));
        }
        _ => None,
    };
    let final_integer_output = match compiled.outputs.as_slice() {
        [CompiledResidentVariablePathOutput::FinalOptionalInteger { name }] => Some(name.as_str()),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalOptionalInteger { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed variable-path integer relation escaped its singleton output profile",
            ));
        }
        _ => None,
    };
    let final_mixed_output = match compiled.outputs.as_slice() {
        [CompiledResidentVariablePathOutput::FinalMixedTypeValues { name }] => Some(name.as_str()),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalMixedTypeValues { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed mixed-type path relation escaped its singleton output profile",
            ));
        }
        _ => None,
    };
    let grouped_path_length_outputs = match compiled.outputs.as_slice() {
        [
            CompiledResidentVariablePathOutput::FinalGroupedNodePaths { name: paths_name },
            CompiledResidentVariablePathOutput::FinalGroupedPathLength { name: length_name },
        ] => Some((paths_name.as_str(), length_name.as_str())),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalGroupedNodePaths { .. }
                        | CompiledResidentVariablePathOutput::FinalGroupedPathLength { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed grouped path-length relation escaped its exact output profile",
            ));
        }
        _ => None,
    };
    let grouped_end_average_outputs = match compiled.outputs.as_slice() {
        [
            CompiledResidentVariablePathOutput::FinalGroupedEndNode { name: end_name },
            CompiledResidentVariablePathOutput::FinalGroupedAveragePathLength {
                name: average_name,
            },
        ] => Some((end_name.as_str(), average_name.as_str())),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalGroupedEndNode { .. }
                        | CompiledResidentVariablePathOutput::FinalGroupedAveragePathLength { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed grouped terminal-node average escaped its exact output profile",
            ));
        }
        _ => None,
    };
    let grouped_minimum_endpoint_outputs = match compiled.outputs.as_slice() {
        [
            CompiledResidentVariablePathOutput::FinalMinimumGroupStartProperty {
                name: start_name,
                property: start_property,
            },
            CompiledResidentVariablePathOutput::FinalMinimumGroupEndProperties {
                name: ends_name,
                property: end_property,
            },
            CompiledResidentVariablePathOutput::FinalMinimumGroupLength { name: length_name },
        ] if start_property == end_property => Some((
            start_name.as_str(),
            ends_name.as_str(),
            length_name.as_str(),
            *start_property,
        )),
        outputs
            if outputs.iter().any(|output| {
                matches!(
                    output,
                    CompiledResidentVariablePathOutput::FinalMinimumGroupStartProperty { .. }
                        | CompiledResidentVariablePathOutput::FinalMinimumGroupEndProperties { .. }
                        | CompiledResidentVariablePathOutput::FinalMinimumGroupLength { .. }
                )
            }) =>
        {
            return Err(Error::internal(
                "sealed minimum path-length endpoint list escaped its exact output profile",
            ));
        }
        _ => None,
    };
    let publication_indices = match validated.final_relation() {
        crate::execution::ResidentVariablePathFinalRelation::SelectedPublications(selected)
        | crate::execution::ResidentVariablePathFinalRelation::OrderedPublications(selected) => {
            selected
                .iter()
                .map(|publication| *publication as usize)
                .collect::<Vec<_>>()
        }
        _ => (0..validated.rows().len()).collect(),
    };
    let mut rows = Vec::with_capacity(
        if path_count_output.is_some()
            || sealed_bound_count_output.is_some()
            || final_integer_output.is_some()
            || final_mixed_output.is_some()
        {
            1
        } else if let crate::execution::ResidentVariablePathFinalRelation::GroupedNodePathsByLength(
            groups,
        ) = validated.final_relation()
        {
            groups.len()
        } else if let crate::execution::ResidentVariablePathFinalRelation::GroupedEndNodeAveragePathLength(
            groups,
        ) = validated.final_relation()
        {
            groups.len()
        } else if let crate::execution::ResidentVariablePathFinalRelation::GroupedMinimumPathLengthEndpointLists(
            groups,
        ) = validated.final_relation()
        {
            groups.len()
        } else if let crate::execution::ResidentVariablePathFinalRelation::Nodes(values) =
            validated.final_relation()
        {
            values.len()
        } else if let crate::execution::ResidentVariablePathFinalRelation::Booleans(values) =
            validated.final_relation()
        {
            values.len()
        } else {
            publication_indices.len()
        },
    );
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    if let Some((end_name, average_name)) = grouped_end_average_outputs {
        let crate::execution::ResidentVariablePathFinalRelation::GroupedEndNodeAveragePathLength(
            groups,
        ) = validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed grouped terminal-node average omitted its final relation",
            ));
        };
        if groups.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "grouped terminal-node average exceeds the result row budget",
            ));
        }
        for group in groups {
            let average = f64::from_bits(group.average_length_bits);
            if !average.is_finite() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "grouped terminal-node average is non-finite",
                ));
            }
            let mut row = Row::new();
            row.insert(end_name.to_owned(), BindingValue::Node(group.end));
            row.insert(
                average_name.to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(OrderedFloat(
                    average,
                )))),
            );
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some((start_name, ends_name, length_name, property)) =
        grouped_minimum_endpoint_outputs
    {
        let crate::execution::ResidentVariablePathFinalRelation::GroupedMinimumPathLengthEndpointLists(
            groups,
        ) = validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed minimum path-length endpoint list omitted its final relation",
            ));
        };
        if groups.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "minimum path-length endpoint list exceeds the result row budget",
            ));
        }
        for group in groups {
            let start = context.graph.node_dense(group.start).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "minimum path-length endpoint group selected a deleted start node",
                )
            })?;
            let start_value = start.property(property).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "minimum path-length endpoint group lost its proven start property",
                )
            })?;
            if !matches!(start_value, ScalarValue::String(_)) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "minimum path-length endpoint start property changed scalar family",
                ));
            }
            let start_value = ResultValue::from_property(start_value)?;
            let ends = group
                .ends
                .iter()
                .map(|end| {
                    let node = context.graph.node_dense(*end).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "minimum path-length endpoint group selected a deleted terminal node",
                        )
                    })?;
                    let value = node.property(property).ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "minimum path-length endpoint group lost its proven terminal property",
                        )
                    })?;
                    if !matches!(value, ScalarValue::String(_)) {
                        return Err(Error::new(
                            ErrorCode::CorruptStorage,
                            "minimum path-length endpoint property changed scalar family",
                        ));
                    }
                    ResultValue::from_property(value).map(BindingValue::Value)
                })
                .collect::<Result<Vec<_>>>()?;
            let mut row = Row::new();
            row.insert(start_name.to_owned(), BindingValue::Value(start_value));
            row.insert(ends_name.to_owned(), BindingValue::List(ends.into()));
            row.insert(
                length_name.to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(i64::from(
                    group.length,
                )))),
            );
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some((paths_name, length_name)) = grouped_path_length_outputs {
        let crate::execution::ResidentVariablePathFinalRelation::GroupedNodePathsByLength(groups) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed grouped path-length projection omitted its final relation",
            ));
        };
        if groups.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "grouped path-length relation exceeds the result row budget",
            ));
        }
        for group in groups {
            let length = i64::from(group.length);
            let paths = group
                .paths
                .iter()
                .map(|path| {
                    BindingValue::List(path.nodes.iter().copied().map(BindingValue::Node).collect())
                })
                .collect();
            let mut row = Row::new();
            row.insert(paths_name.to_owned(), BindingValue::List(paths));
            row.insert(
                length_name.to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(length))),
            );
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = final_mixed_output {
        let crate::execution::ResidentVariablePathFinalRelation::MixedTypeValues(values) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed mixed-type path projection omitted its final relation",
            ));
        };
        if values.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "sealed mixed-type path relation exceeds the result row budget",
            ));
        }
        for value in values {
            use crate::execution::ResidentVariablePathMixedTypeValue as Mixed;
            let publication = match value {
                Mixed::Node(publication)
                | Mixed::Relationship(publication)
                | Mixed::Path(publication) => Some(*publication as usize),
                _ => None,
            };
            let path = publication
                .map(|publication| {
                    validated
                        .rows()
                        .get(publication)
                        .and_then(|row| row.path.as_ref())
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "sealed mixed-type path value names a foreign publication",
                            )
                        })
                })
                .transpose()?;
            let binding = match value {
                Mixed::Map => BindingValue::Map(
                    BTreeMap::from([(
                        "a".to_owned(),
                        BindingValue::Value(ResultValue::Scalar(ScalarValue::String(Arc::from(
                            "map",
                        )))),
                    )])
                    .into(),
                ),
                Mixed::Node(_) => BindingValue::Node(
                    path.and_then(|path| path.nodes.first())
                        .copied()
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "sealed mixed-type node value omitted its path start",
                            )
                        })?,
                ),
                Mixed::Relationship(_) => BindingValue::Relationship(
                    path.and_then(|path| path.relationships.first())
                        .copied()
                        .ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "sealed mixed-type relationship value omitted its one-hop edge",
                            )
                        })?,
                ),
                Mixed::List => BindingValue::List(
                    vec![BindingValue::Value(ResultValue::Scalar(
                        ScalarValue::String(Arc::from("list")),
                    ))]
                    .into(),
                ),
                Mixed::Path(_) => {
                    let path = path.ok_or_else(|| {
                        Error::new(
                            ErrorCode::CorruptStorage,
                            "sealed mixed-type path value omitted its publication",
                        )
                    })?;
                    BindingValue::Path {
                        nodes: path.nodes.clone(),
                        relationships: path.relationships.clone(),
                    }
                }
                Mixed::String => {
                    BindingValue::Value(ResultValue::Scalar(ScalarValue::String(Arc::from("text"))))
                }
                Mixed::Boolean => {
                    BindingValue::Value(ResultValue::Scalar(ScalarValue::Boolean(false)))
                }
                Mixed::Number => {
                    BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(OrderedFloat(1.5))))
                }
                Mixed::NaN => BindingValue::Value(ResultValue::Scalar(ScalarValue::Float(
                    OrderedFloat(f64::NAN),
                ))),
                Mixed::Null => BindingValue::Value(ResultValue::Scalar(ScalarValue::Null)),
            };
            let mut row = Row::new();
            row.insert(output_name.to_owned(), binding);
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = final_nodes_output {
        let crate::execution::ResidentVariablePathFinalRelation::Nodes(values) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed variable-path node projection omitted its final relation",
            ));
        };
        if values.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "sealed variable-path node relation exceeds the result row budget",
            ));
        }
        for value in values {
            let mut row = Row::new();
            row.insert(output_name.to_owned(), BindingValue::Node(*value));
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = final_integer_output {
        let crate::execution::ResidentVariablePathFinalRelation::OptionalInteger(value) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "sealed variable-path aggregate omitted its nullable integer relation",
            ));
        };
        let mut row = Row::new();
        row.insert(
            output_name.to_owned(),
            BindingValue::Value(ResultValue::Scalar(
                value.map_or(ScalarValue::Null, ScalarValue::Integer),
            )),
        );
        rows.push(row);
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = path_equality_output {
        let crate::execution::ResidentVariablePathFinalRelation::Booleans(values) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "independent path equality omitted its sealed boolean relation",
            ));
        };
        if values.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "independent path equality exceeds the result row budget",
            ));
        }
        for value in values {
            let mut row = Row::new();
            row.insert(
                output_name.to_owned(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Boolean(*value))),
            );
            rows.push(row);
        }
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = sealed_bound_count_output {
        let crate::execution::ResidentVariablePathFinalRelation::Count(count) =
            validated.final_relation()
        else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "bound-relationship path count omitted its sealed backend relation",
            ));
        };
        let count = i64::try_from(*count).map_err(|_| {
            Error::new(
                ErrorCode::CorruptStorage,
                "sealed bound-relationship path count exceeds INTEGER",
            )
        })?;
        let mut row = Row::new();
        row.insert(
            output_name.to_owned(),
            BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(count))),
        );
        rows.push(row);
        for publication in validated.rows() {
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    } else if let Some(output_name) = path_count_output {
        let mut count = 0_usize;
        for publication in validated.rows() {
            check_execution(context)?;
            let Some(path) = publication.path.as_ref() else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "mandatory resident path count published a null path",
                ));
            };
            if path.relationships.is_empty() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "unbounded Match9 relationship count published an empty relationship list",
                ));
            }
            count = count.checked_add(1).ok_or_else(|| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "resident path count exceeds host addressability",
                )
            })?;
            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
        let count = i64::try_from(count).map_err(|_| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "resident path count exceeds INTEGER",
            )
        })?;
        let mut row = Row::new();
        row.insert(
            output_name.to_owned(),
            BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(count))),
        );
        rows.push(row);
    } else {
        for publication_index in publication_indices {
            check_execution(context)?;
            let publication = validated.rows().get(publication_index).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "selected variable-path relation names a foreign publication",
                )
            })?;
            let path = publication.path.as_ref();
            let mut row = Row::new();
            for output in &compiled.outputs {
                let value = match output {
                    CompiledResidentVariablePathOutput::Node { position, .. } => {
                        variable_path_publication_node(publication, *position)?
                            .map_or(BindingValue::Null, BindingValue::Node)
                    }
                    CompiledResidentVariablePathOutput::NodeProperty {
                        position, property, ..
                    } => {
                        if let Some(dense) = variable_path_publication_node(publication, *position)?
                        {
                            let node = context.graph.node_dense(dense).ok_or_else(|| {
                                Error::new(
                                    ErrorCode::CorruptStorage,
                                    "validated variable path selected a deleted projected node",
                                )
                            })?;
                            node.property(*property).map_or(
                                Ok(BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))),
                                |value| ResultValue::from_property(value).map(BindingValue::Value),
                            )?
                        } else {
                            BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))
                        }
                    }
                    CompiledResidentVariablePathOutput::Path { .. } => {
                        path.map_or(BindingValue::Null, |path| BindingValue::Path {
                            nodes: path.nodes.clone(),
                            relationships: path.relationships.clone(),
                        })
                    }
                    CompiledResidentVariablePathOutput::Nodes { .. } => {
                        path.map_or(BindingValue::Null, |path| {
                            BindingValue::List(
                                path.nodes.iter().copied().map(BindingValue::Node).collect(),
                            )
                        })
                    }
                    CompiledResidentVariablePathOutput::Relationships { .. } => {
                        path.map_or(BindingValue::Null, |path| {
                            BindingValue::List(
                                path.relationships
                                    .iter()
                                    .copied()
                                    .map(BindingValue::Relationship)
                                    .collect(),
                            )
                        })
                    }
                    CompiledResidentVariablePathOutput::OneHopEntityList { .. } => {
                        let (start, relationship, end) =
                            variable_path_publication_one_hop_entities(publication)?;
                        BindingValue::List(
                            vec![
                                BindingValue::Node(start),
                                BindingValue::Relationship(relationship),
                                BindingValue::Node(end),
                            ]
                            .into(),
                        )
                    }
                    CompiledResidentVariablePathOutput::OneHopEntityMap {
                        start_key,
                        relationship_key,
                        end_key,
                        ..
                    } => {
                        let (start, relationship, end) =
                            variable_path_publication_one_hop_entities(publication)?;
                        BindingValue::Map(
                            BTreeMap::from([
                                (start_key.clone(), BindingValue::Node(start)),
                                (
                                    relationship_key.clone(),
                                    BindingValue::Relationship(relationship),
                                ),
                                (end_key.clone(), BindingValue::Node(end)),
                            ])
                            .into(),
                        )
                    }
                    CompiledResidentVariablePathOutput::OneHopRelationship { .. } => {
                        let (_, relationship, _) =
                            variable_path_publication_one_hop_entities(publication)?;
                        BindingValue::Relationship(relationship)
                    }
                    CompiledResidentVariablePathOutput::LastRelationship { .. } => path
                        .and_then(|path| path.relationships.last())
                        .copied()
                        .map_or(BindingValue::Null, BindingValue::Relationship),
                    CompiledResidentVariablePathOutput::CountRelationships { .. } => {
                        return Err(Error::internal(
                            "resident variable-path relationship count reached row-wise publication",
                        ));
                    }
                    CompiledResidentVariablePathOutput::CountBoundUndirectedRelationshipPaths {
                        ..
                    } => {
                        return Err(Error::internal(
                            "resident bound-relationship path count reached row-wise publication",
                        ));
                    }
                    CompiledResidentVariablePathOutput::Length { .. } => {
                        if let Some(path) = path {
                            let length = i64::try_from(path.relationships.len()).map_err(|_| {
                                Error::new(
                                    ErrorCode::CorruptStorage,
                                    "validated variable path length exceeds the Cypher integer domain",
                                )
                            })?;
                            BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(length)))
                        } else {
                            BindingValue::Null
                        }
                    }
                    CompiledResidentVariablePathOutput::PathEquality { .. } => {
                        return Err(Error::internal(
                            "sealed variable-path final relation reached row-wise publication",
                        ));
                    }
                    CompiledResidentVariablePathOutput::FinalNodes { .. }
                    | CompiledResidentVariablePathOutput::FinalOptionalInteger { .. }
                    | CompiledResidentVariablePathOutput::FinalMixedTypeValues { .. }
                    | CompiledResidentVariablePathOutput::FinalGroupedNodePaths { .. }
                    | CompiledResidentVariablePathOutput::FinalGroupedPathLength { .. }
                    | CompiledResidentVariablePathOutput::FinalGroupedEndNode { .. }
                    | CompiledResidentVariablePathOutput::FinalGroupedAveragePathLength {
                        ..
                    }
                    | CompiledResidentVariablePathOutput::FinalMinimumGroupStartProperty {
                        ..
                    }
                    | CompiledResidentVariablePathOutput::FinalMinimumGroupEndProperties {
                        ..
                    }
                    | CompiledResidentVariablePathOutput::FinalMinimumGroupLength { .. } => {
                        return Err(Error::internal(
                            "sealed variable-path post projection reached row-wise publication",
                        ));
                    }
                };
                row.insert(output.name().to_owned(), value);
            }
            rows.push(row);

            record_variable_path_publication_dependencies(publication, context, &mut dependencies)?;
        }
    }
    let output_names = compiled
        .outputs
        .iter()
        .map(|output| output.name().to_owned())
        .collect::<Vec<_>>();
    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_nullable_relation_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentNullableRelationPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let generation = compiled.request.generation;
    if !resident_catalog_matches_canonical(context)
        || generation.catalog_generation != context.binding_catalog.optimizer_generation()
        || generation.project != context.project_id
        || generation.bookmark != context.bookmark
        || generation.graph_revision != context.graph.revision()
        || generation.layout_version != context.graph.layout_version()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident nullable relation does not match the canonical graph/catalog generation",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident nullable backend does not own the requested canonical snapshot",
        ));
    }

    check_execution(context)?;
    if !compiled.request.predicate_program.is_empty()
        && !pinned.supports_nullable_relation_predicates()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "selected backend has no native nullable predicate/filter stages",
        ));
    }
    if compiled.request.program.requires_stable_scope_limit()?
        && !pinned.supports_nullable_relation_scope_limit()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "selected backend has no native nullable stable scope-limit stage",
        ));
    }
    if compiled.request.program.requires_existing_relationship()?
        && !pinned.supports_nullable_relation_existing_relationship()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "selected backend has no native nullable existing-relationship expansion",
        ));
    }
    if compiled
        .request
        .predicate_program
        .requires_relationship_endpoint_seed()
        && !pinned.supports_nullable_relation_relationship_endpoint_seed()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "selected backend has no native nullable relationship-endpoint seed",
        ));
    }
    if compiled
        .request
        .predicate_program
        .requires_string_property_equality()
        && !pinned.supports_nullable_relation_string_property_equality()
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "selected backend has no native nullable string-property equality",
        ));
    }
    let raw = pinned.execute_nullable_relation(&compiled.request, &context.cancellation)?;
    let completion = match pinned.kind() {
        crate::execution::BackendKind::Cpu => ResidentDeviceCompletion::CpuReference,
        crate::execution::BackendKind::Metal => ResidentDeviceCompletion::Metal,
        crate::execution::BackendKind::Cuda => {
            return Err(Error::new(
                ErrorCode::GpuAdmissionFailure,
                "selected backend has no validated nullable-relation completion kind",
            ));
        }
    };
    let validated = raw.validate(&compiled.request, completion)?;
    check_execution(context)?;
    let parts = validated.into_parts();
    if parts.row_count > context.max_result_rows || parts.columns.len() != compiled.outputs.len() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident nullable result violates its output row or column boundary",
        ));
    }
    for (column, output) in parts.columns.iter().zip(&compiled.outputs) {
        if column.source() != output.source.clone() || column.source_rows().len() != parts.row_count
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "validated resident nullable output disagrees with the compiled projection",
            ));
        }
    }

    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }

    // Decode every private device column before exposing schema or batches. Scalar properties are
    // read only from the validated device-authored payload; the canonical graph is consulted for
    // their source entity's visibility and dependency revision, never for the property value.
    let graph = GraphReadView::new(context.graph);
    let mut decoded_columns = Vec::with_capacity(parts.columns.len());
    for (column, output) in parts.columns.iter().zip(&compiled.outputs) {
        let mut values = Vec::with_capacity(parts.row_count);
        for position in 0..parts.row_count {
            if position.is_multiple_of(4096) {
                check_execution(context)?;
            }
            let dense = column.source_rows()[position];
            record_resident_nullable_source_dependency(
                dense,
                output.source.kind(),
                plan,
                context,
                &mut dependencies,
            )?;
            values.push(resident_nullable_output_value(
                column, position, dense, &graph,
            )?);
        }
        let value_type = result_values_type(&values);
        decoded_columns.push((output.name.clone(), value_type, values));
    }

    let mut private_path_columns = BTreeSet::new();
    for (&start, &(relationship, end)) in &compiled.one_hop_paths {
        let columns = [start, relationship, end].map(|index| decoded_columns.get(index));
        let [
            Some(start_column),
            Some(relationship_column),
            Some(end_column),
        ] = columns
        else {
            return Err(corrupt_resident_nullable_output(
                "path projection omitted an entity column",
            ));
        };
        let values = start_column
            .2
            .iter()
            .zip(&relationship_column.2)
            .zip(&end_column.2)
            .map(
                |((start, relationship), end)| match (start, relationship, end) {
                    (_, ResultValue::Scalar(ScalarValue::Null), _) => {
                        Ok(ResultValue::Scalar(ScalarValue::Null))
                    }
                    (
                        ResultValue::Node(start),
                        ResultValue::Relationship(relationship),
                        ResultValue::Node(end),
                    ) if (relationship.source == start.id && relationship.target == end.id)
                        || (relationship.target == start.id && relationship.source == end.id) =>
                    {
                        Ok(ResultValue::Path {
                            nodes: vec![start.clone(), end.clone()],
                            relationships: vec![relationship.clone()],
                        })
                    }
                    _ => Err(corrupt_resident_nullable_output(
                        "path projection returned inconsistent entity identities",
                    )),
                },
            )
            .collect::<Result<Vec<_>>>()?;
        let value_type = result_values_type(&values);
        decoded_columns[start].1 = value_type;
        decoded_columns[start].2 = values;
        private_path_columns.insert(relationship);
        private_path_columns.insert(end);
    }
    let decoded_columns = decoded_columns
        .into_iter()
        .enumerate()
        .filter_map(|(index, column)| (!private_path_columns.contains(&index)).then_some(column))
        .collect::<Vec<_>>();

    let schema = decoded_columns
        .iter()
        .map(|(name, value_type, _)| (name.clone(), value_type.clone()))
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    let batch_size = context.max_batch_rows.max(1);
    for start in (0..parts.row_count).step_by(batch_size) {
        let end = start.saturating_add(batch_size).min(parts.row_count);
        let batch = ResultBatch {
            row_count: end - start,
            columns: decoded_columns
                .iter()
                .map(|(name, value_type, values)| ResultColumn {
                    name: name.clone(),
                    value_type: value_type.clone(),
                    values: values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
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
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn resident_nullable_output_value(
    column: &ResidentNullableRelationOutputColumn,
    position: usize,
    dense: u32,
    graph: &GraphReadView<'_>,
) -> Result<ResultValue> {
    match column {
        ResidentNullableRelationOutputColumn::Entity { kind, .. } => {
            if dense == crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW {
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            match kind {
                ResidentNullableRelationBindingKind::Node => {
                    materialize_node(graph, dense).map(ResultValue::Node)
                }
                ResidentNullableRelationBindingKind::Relationship => {
                    materialize_edge(graph, dense).map(ResultValue::Relationship)
                }
            }
        }
        ResidentNullableRelationOutputColumn::IntegerProperty {
            values, validity, ..
        }
        | ResidentNullableRelationOutputColumn::StringPropertyToInteger {
            values, validity, ..
        } => {
            let value = *values.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output("integer payload omitted a projected row")
            })?;
            match resident_nullable_validity(validity, position)? {
                false if value == 0 => Ok(ResultValue::Scalar(ScalarValue::Null)),
                false => Err(corrupt_resident_nullable_output(
                    "null integer payload is not canonical zero",
                )),
                true => Ok(ResultValue::Scalar(ScalarValue::Integer(value))),
            }
        }
        ResidentNullableRelationOutputColumn::FloatProperty { bits, validity, .. }
        | ResidentNullableRelationOutputColumn::IntegerPropertyToFloat { bits, validity, .. } => {
            let bits = *bits.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output("float payload omitted a projected row")
            })?;
            match resident_nullable_validity(validity, position)? {
                false if bits == 0 => Ok(ResultValue::Scalar(ScalarValue::Null)),
                false => Err(corrupt_resident_nullable_output(
                    "null float payload is not canonical zero",
                )),
                true if f64::from_bits(bits).is_finite() => Ok(ResultValue::Scalar(
                    ScalarValue::Float(OrderedFloat(f64::from_bits(bits))),
                )),
                true => Err(corrupt_resident_nullable_output(
                    "float payload is not finite",
                )),
            }
        }
        ResidentNullableRelationOutputColumn::StringProperty {
            maximum_bytes,
            offsets,
            bytes,
            validity,
            ..
        } => {
            let start = usize::try_from(*offsets.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output("string offsets omitted a projected row")
            })?)
            .map_err(|_| corrupt_resident_nullable_output("string offset exceeds usize"))?;
            let terminal = position.checked_add(1).ok_or_else(|| {
                corrupt_resident_nullable_output("string row position overflowed")
            })?;
            let end = usize::try_from(*offsets.get(terminal).ok_or_else(|| {
                corrupt_resident_nullable_output("string offsets omitted a terminal boundary")
            })?)
            .map_err(|_| corrupt_resident_nullable_output("string offset exceeds usize"))?;
            let width = end.checked_sub(start).ok_or_else(|| {
                corrupt_resident_nullable_output("string offsets are not monotonic")
            })?;
            let maximum_bytes = usize::try_from(*maximum_bytes).map_err(|_| {
                corrupt_resident_nullable_output("declared string width exceeds usize")
            })?;
            if width > maximum_bytes {
                return Err(corrupt_resident_nullable_output(
                    "string payload exceeds its declared width",
                ));
            }
            let valid = resident_nullable_validity(validity, position)?;
            if !valid {
                if start != end {
                    return Err(corrupt_resident_nullable_output(
                        "null string payload owns a non-empty byte range",
                    ));
                }
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            let value = bytes.get(start..end).ok_or_else(|| {
                corrupt_resident_nullable_output("string offsets exceed the payload arena")
            })?;
            let value = std::str::from_utf8(value).map_err(|_| {
                corrupt_resident_nullable_output("string payload is not valid UTF-8")
            })?;
            Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(value))))
        }
        ResidentNullableRelationOutputColumn::IntegerPropertyToString {
            offsets,
            bytes,
            validity,
            ..
        } => {
            let start = usize::try_from(*offsets.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "integer-to-string offsets omitted a projected row",
                )
            })?)
            .map_err(|_| {
                corrupt_resident_nullable_output("integer-to-string offset exceeds usize")
            })?;
            let terminal = position.checked_add(1).ok_or_else(|| {
                corrupt_resident_nullable_output("integer-to-string row position overflowed")
            })?;
            let end = usize::try_from(*offsets.get(terminal).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "integer-to-string offsets omitted a terminal boundary",
                )
            })?)
            .map_err(|_| {
                corrupt_resident_nullable_output("integer-to-string offset exceeds usize")
            })?;
            let width = end.checked_sub(start).ok_or_else(|| {
                corrupt_resident_nullable_output("integer-to-string offsets are not monotonic")
            })?;
            if width
                > usize::try_from(
                    crate::execution::RESIDENT_NULLABLE_RELATION_INTEGER_STRING_MAXIMUM_BYTES,
                )
                .map_err(|_| {
                    corrupt_resident_nullable_output("integer-to-string width bound exceeds usize")
                })?
            {
                return Err(corrupt_resident_nullable_output(
                    "integer-to-string payload exceeds its width bound",
                ));
            }
            let valid = resident_nullable_validity(validity, position)?;
            if !valid {
                if start != end {
                    return Err(corrupt_resident_nullable_output(
                        "null integer-to-string payload owns a non-empty byte range",
                    ));
                }
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            let value = bytes.get(start..end).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "integer-to-string offsets exceed the payload arena",
                )
            })?;
            let value = std::str::from_utf8(value).map_err(|_| {
                corrupt_resident_nullable_output("integer-to-string payload is not valid UTF-8")
            })?;
            Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(value))))
        }
        ResidentNullableRelationOutputColumn::RelationshipType {
            relationship_types, ..
        } => {
            let relationship_type = *relationship_types.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "relationship-type payload omitted a projected row",
                )
            })?;
            if dense == crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW {
                if relationship_type.0 != 0 {
                    return Err(corrupt_resident_nullable_output(
                        "null relationship-type payload is not canonical zero",
                    ));
                }
                return Ok(ResultValue::Scalar(ScalarValue::Null));
            }
            let edge = graph.edge_dense(dense).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "relationship-type source row is absent from the canonical graph",
                )
            })?;
            if edge.relationship_type() != relationship_type {
                return Err(corrupt_resident_nullable_output(
                    "relationship-type payload disagrees with its canonical source edge",
                ));
            }
            let name = graph
                .relationship_type_name(relationship_type)
                .ok_or_else(|| {
                    corrupt_resident_nullable_output(
                        "relationship-type payload names an absent catalog token",
                    )
                })?;
            Ok(ResultValue::Scalar(ScalarValue::String(Arc::from(name))))
        }
        ResidentNullableRelationOutputColumn::EntityLabelPredicate {
            values, validity, ..
        } => {
            let value = *values.get(position).ok_or_else(|| {
                corrupt_resident_nullable_output(
                    "entity-label Boolean payload omitted a projected row",
                )
            })?;
            if value > 1 {
                return Err(corrupt_resident_nullable_output(
                    "entity-label Boolean payload is not canonical",
                ));
            }
            match resident_nullable_validity(validity, position)? {
                false if value == 0 => Ok(ResultValue::Scalar(ScalarValue::Null)),
                false => Err(corrupt_resident_nullable_output(
                    "null entity-label payload is not canonical zero",
                )),
                true => Ok(ResultValue::Scalar(ScalarValue::Boolean(value != 0))),
            }
        }
        ResidentNullableRelationOutputColumn::NullProperty { .. } => {
            Ok(ResultValue::Scalar(ScalarValue::Null))
        }
    }
}

pub(super) fn resident_nullable_validity(validity: &[u8], position: usize) -> Result<bool> {
    match validity.get(position) {
        Some(0) => Ok(false),
        Some(1) => Ok(true),
        Some(_) => Err(corrupt_resident_nullable_output(
            "scalar validity must be zero or one",
        )),
        None => Err(corrupt_resident_nullable_output(
            "scalar validity omitted a projected row",
        )),
    }
}

pub(super) fn corrupt_resident_nullable_output(message: &'static str) -> Error {
    Error::new(ErrorCode::CorruptStorage, message)
}

pub(super) fn record_resident_nullable_source_dependency(
    dense: u32,
    kind: ResidentNullableRelationBindingKind,
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    dependencies: &mut TransactionDependencies,
) -> Result<()> {
    if dense == crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW {
        return Ok(());
    }
    match kind {
        ResidentNullableRelationBindingKind::Node => {
            let node = context.graph.node_dense(dense).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident nullable result selected a missing canonical node",
                )
            })?;
            if !plan.read_layers.contains_layer(node.layer()) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident nullable result selected a node outside visible layers",
                ));
            }
            dependencies
                .entities
                .insert(EntityDependency::Node(node.id()), node.revision());
        }
        ResidentNullableRelationBindingKind::Relationship => {
            let edge = context.graph.edge_dense(dense).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident nullable result selected a missing canonical relationship",
                )
            })?;
            if !plan.read_layers.contains_layer(edge.layer()) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident nullable result selected a relationship outside visible layers",
                ));
            }
            dependencies
                .entities
                .insert(EntityDependency::Relationship(edge.id()), edge.revision());
        }
    }
    Ok(())
}

pub(super) fn execute_resident_row_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentRowPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if !resident_catalog_matches_canonical(context) {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident typed-row catalog does not match the canonical graph catalog",
        ));
    }

    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident typed-row backend does not own the requested canonical snapshot",
        ));
    }

    check_execution(context)?;
    let raw = pinned.execute_row_program(&compiled.request, &context.cancellation)?;
    let validated = raw.validate(&compiled.request, pinned.kind())?;
    check_execution(context)?;
    let parts = validated.into_parts();
    let row_count = parts.source_positions.len();
    if row_count > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident typed-row result exceeded the query row budget",
        ));
    }

    for output in &compiled.outputs {
        match output.source {
            CompiledResidentRowOutputSource::Node(binding) => {
                if resident_node_rows(&parts.rows, binding)?.len() != row_count {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident typed-row node column is misaligned",
                    ));
                }
            }
            CompiledResidentRowOutputSource::ProjectedRegister { column, value_type } => {
                let projected = parts.projected_columns.get(column).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident typed-row scalar column is absent",
                    )
                })?;
                if projected.column.value_type() != value_type
                    || projected.column.len() != row_count
                {
                    return Err(Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident typed-row scalar column is misaligned",
                    ));
                }
            }
        }
    }

    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }

    // Validate the complete private device result against the canonical graph before exposing
    // schema or batches. This prevents a stale/corrupt device row from producing a partial
    // client-visible result.
    let mut rows = Vec::with_capacity(row_count);
    for position in 0..row_count {
        if position.is_multiple_of(4096) {
            check_execution(context)?;
        }
        let mut row = Row::new();
        for output in &compiled.outputs {
            let value = match output.source {
                CompiledResidentRowOutputSource::Node(binding) => {
                    let dense = resident_node_rows(&parts.rows, binding)?[position];
                    if dense == crate::execution::RESIDENT_NULL_ROW {
                        BindingValue::Null
                    } else {
                        let node = context.graph.node_dense(dense).ok_or_else(|| {
                            Error::new(
                                ErrorCode::CorruptStorage,
                                "resident typed-row result selected a missing or deleted canonical node",
                            )
                        })?;
                        if !plan.read_layers.contains_layer(node.layer()) {
                            return Err(Error::new(
                                ErrorCode::CorruptStorage,
                                "resident typed-row result selected a node outside the query's visible layers",
                            ));
                        }
                        dependencies
                            .entities
                            .insert(EntityDependency::Node(node.id()), node.revision());
                        BindingValue::Node(dense)
                    }
                }
                CompiledResidentRowOutputSource::ProjectedRegister {
                    column,
                    value_type: _,
                } => {
                    let projected = &parts.projected_columns[column].column;
                    let valid = projected.validity()[position] != 0;
                    if !valid {
                        BindingValue::Null
                    } else if let ResidentRowColumn::List {
                        offsets,
                        values,
                        element_validity,
                        ..
                    } = projected
                    {
                        let start = offsets[position] as usize;
                        let end = offsets[position + 1] as usize;
                        BindingValue::List(
                            values[start..end]
                                .iter()
                                .zip(&element_validity[start..end])
                                .map(|(value, valid)| {
                                    if *valid == 0 {
                                        BindingValue::Null
                                    } else {
                                        BindingValue::Value(ResultValue::Scalar(
                                            ScalarValue::Integer(*value),
                                        ))
                                    }
                                })
                                .collect(),
                        )
                    } else {
                        let scalar = match projected {
                            ResidentRowColumn::Boolean { values, .. } => {
                                ScalarValue::Boolean(values[position] != 0)
                            }
                            ResidentRowColumn::Integer { values, .. } => {
                                ScalarValue::Integer(values[position])
                            }
                            ResidentRowColumn::Float { bits, .. } => {
                                ScalarValue::Float(OrderedFloat(f64::from_bits(bits[position])))
                            }
                            ResidentRowColumn::String { offsets, bytes, .. } => {
                                let start = offsets[position] as usize;
                                let end = offsets[position + 1] as usize;
                                let value =
                                    std::str::from_utf8(&bytes[start..end]).map_err(|_| {
                                        Error::new(
                                            ErrorCode::CorruptStorage,
                                            "validated resident typed-row string is not UTF-8",
                                        )
                                    })?;
                                ScalarValue::String(Arc::from(value))
                            }
                            ResidentRowColumn::Date { days, .. } => {
                                ScalarValue::Date(days[position])
                            }
                            ResidentRowColumn::LocalTime { nanos, .. } => {
                                ScalarValue::LocalTime(nanos[position])
                            }
                            ResidentRowColumn::ZonedTime {
                                nanos,
                                offset_seconds,
                                ..
                            } => ScalarValue::ZonedTime {
                                nanos: nanos[position],
                                offset_seconds: offset_seconds[position],
                            },
                            ResidentRowColumn::LocalDateTime { seconds, nanos, .. } => {
                                ScalarValue::LocalDateTime {
                                    seconds: seconds[position],
                                    nanos: nanos[position],
                                }
                            }
                            ResidentRowColumn::ZonedDateTime {
                                seconds,
                                nanos,
                                timezone_offsets,
                                timezone_bytes,
                                ..
                            } => {
                                let start = timezone_offsets[position] as usize;
                                let end = timezone_offsets[position + 1] as usize;
                                let timezone = std::str::from_utf8(&timezone_bytes[start..end])
                                    .map_err(|_| {
                                        Error::new(
                                            ErrorCode::CorruptStorage,
                                            "validated resident typed-row timezone is not UTF-8",
                                        )
                                    })?;
                                ScalarValue::ZonedDateTime {
                                    seconds: seconds[position],
                                    nanos: nanos[position],
                                    timezone: Arc::from(timezone),
                                }
                            }
                            ResidentRowColumn::List { .. } => {
                                unreachable!("resident list projection bypassed list publication")
                            }
                        };
                        BindingValue::Value(ResultValue::Scalar(scalar))
                    }
                }
            };
            row.insert(output.name.clone(), value);
        }
        rows.push(row);
    }

    let output_names = compiled
        .outputs
        .iter()
        .map(|output| output.name.clone())
        .collect::<Vec<_>>();
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_value_matrix_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentValueMatrixPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let resident = backend.execute_node_pipeline(&compiled.request, &context.cancellation)?;
    let row_count = resident.start_rows.len();
    if row_count > context.max_result_rows
        || compiled.request.expansion_steps().count() != 1
        || resident.end_rows.len() != row_count
        || resident.edge_rows.len() != row_count
        || !resident.intermediate_node_rows.is_empty()
        || !resident.intermediate_edge_rows.is_empty()
        || resident.value_left_indices.len() != row_count
        || resident.value_right_indices.len() != row_count
        || !resident.integer_columns.is_empty()
        || !resident.boolean_columns.is_empty()
        || resident
            .value_left_indices
            .iter()
            .chain(&resident.value_right_indices)
            .any(|index| *index as usize >= compiled.values.len())
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident value matrix returned inconsistent row columns",
        ));
    }
    let graph = GraphReadView::new(context.graph);
    let materialize =
        |source: &ResidentValueMatrixOutput, position: usize| -> Result<ResultValue> {
            match source {
                ResidentValueMatrixOutput::Node(binding) => {
                    let dense = *resident_node_rows(&resident, *binding)?
                        .get(position)
                        .ok_or_else(|| Error::internal("resident matrix node row disappeared"))?;
                    materialize_node(&graph, dense).map(ResultValue::Node)
                }
                ResidentValueMatrixOutput::Relationship => {
                    let dense = *resident.edge_rows.get(position).ok_or_else(|| {
                        Error::internal("resident matrix relationship row disappeared")
                    })?;
                    materialize_edge(&graph, dense).map(ResultValue::Relationship)
                }
                ResidentValueMatrixOutput::Path => Ok(ResultValue::Path {
                    nodes: vec![
                        materialize_node(
                            &graph,
                            *resident.start_rows.get(position).ok_or_else(|| {
                                Error::internal("resident matrix path start row disappeared")
                            })?,
                        )?,
                        materialize_node(
                            &graph,
                            *resident.end_rows.get(position).ok_or_else(|| {
                                Error::internal("resident matrix path end row disappeared")
                            })?,
                        )?,
                    ],
                    relationships: vec![materialize_edge(
                        &graph,
                        *resident.edge_rows.get(position).ok_or_else(|| {
                            Error::internal("resident matrix path relationship row disappeared")
                        })?,
                    )?],
                }),
                ResidentValueMatrixOutput::Literal(value) => Ok(value.clone()),
            }
        };
    let left_values = resident
        .value_left_indices
        .iter()
        .enumerate()
        .map(|(position, index)| {
            materialize(
                compiled
                    .values
                    .get(*index as usize)
                    .ok_or_else(|| Error::internal("resident matrix left value disappeared"))?,
                position,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let right_values = resident
        .value_right_indices
        .iter()
        .enumerate()
        .map(|(position, index)| {
            materialize(
                compiled
                    .values
                    .get(*index as usize)
                    .ok_or_else(|| Error::internal("resident matrix right value disappeared"))?,
                position,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let columns = vec![
        ResultColumn {
            name: compiled.left_name.clone(),
            value_type: result_values_type(&left_values),
            values: left_values,
        },
        ResultColumn {
            name: compiled.right_name.clone(),
            value_type: result_values_type(&right_values),
            values: right_values,
        },
    ];
    let schema = columns
        .iter()
        .map(|column| (column.name.clone(), column.value_type.clone()))
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..row_count).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(row_count);
        let batch = ResultBatch {
            row_count: end - start,
            columns: columns
                .iter()
                .map(|column| ResultColumn {
                    name: column.name.clone(),
                    value_type: column.value_type.clone(),
                    values: column.values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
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
    let mut nodes = BTreeSet::new();
    for dense in resident.start_rows.iter().chain(&resident.end_rows) {
        if !nodes.insert(*dense) {
            continue;
        }
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident value matrix selected a deleted node",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
    }
    let mut edges = BTreeSet::new();
    for dense in &resident.edge_rows {
        if !edges.insert(*dense) {
            continue;
        }
        let edge = context.graph.edge_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident value matrix selected a deleted relationship",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Relationship(edge.id()), edge.revision());
    }
    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_literal_sort_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentLiteralSortPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let expected_rows = compiled.device_limit.unwrap_or(compiled.rows.len());
    let sorted = backend.sort_rows(
        &ResidentSortRequest {
            project: context.project_id,
            row_count: compiled.rows.len(),
            keys: compiled.keys.clone(),
            limit: compiled.device_limit,
        },
        &context.cancellation,
    )?;
    if sorted.positions.len() != expected_rows {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "native literal sort returned the wrong row count",
        ));
    }
    let mut seen = vec![false; compiled.rows.len()];
    let mut ordered = Vec::with_capacity(sorted.positions.len());
    for position in sorted.positions {
        let position = position as usize;
        let Some(source) = compiled.rows.get(position) else {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "native literal sort returned an out-of-range row position",
            ));
        };
        if std::mem::replace(
            seen.get_mut(position).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "native literal sort returned an unaddressable row position",
                )
            })?,
            true,
        ) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "native literal sort returned a duplicate row position",
            ));
        }
        ordered.push(source);
    }
    let mut rows = Vec::new();
    let take = compiled.output_limit.unwrap_or(usize::MAX);
    for source in ordered.into_iter().skip(compiled.offset).take(take) {
        if rows.len() >= context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "native literal sort exceeded the result row budget",
            ));
        }
        let mut row = Row::new();
        for name in &compiled.output_names {
            let value = source.get(name).cloned().ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "native literal sort final projection omitted a column",
                )
            })?;
            row.insert(name.clone(), BindingValue::Value(value));
        }
        rows.push(row);
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_range_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentRangePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let output = backend.execute_range_program(&compiled.request, &context.cancellation)?;
    if output.values.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident range program exceeded the result row budget",
        ));
    }
    let values = output
        .values
        .into_iter()
        .map(|value| ResultValue::Scalar(ScalarValue::Integer(value)))
        .collect();
    let mut row = Row::new();
    row.insert(
        compiled.output_name.clone(),
        BindingValue::Value(ResultValue::List(values)),
    );
    let graph = GraphReadView::new(context.graph);
    let columns = vec![compiled.output_name.clone()];
    let result = rows_to_result(
        &[row],
        &columns,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

/// Publish one relation-aware temporal arithmetic command only after the pinned backend has
/// completed every scan, property load, arithmetic instruction, and final boundary obligation.
/// The host converts already-validated typed cells to the public result representation; it never
/// evaluates or repairs an expression from the source query.
pub(super) fn execute_resident_temporal_arithmetic_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentTemporalArithmeticPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    if !resident_catalog_matches_canonical(context) {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident temporal arithmetic catalog does not match the canonical graph catalog",
        ));
    }
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if !pinned.supports_native_temporal_arithmetic_program()
        || pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend does not own the requested temporal arithmetic generation",
        ));
    }
    check_execution(context)?;
    let raw =
        pinned.execute_temporal_arithmetic_program(&compiled.request, &context.cancellation)?;
    let validated = raw.validate_for_publication(&compiled.request, pinned.kind())?;
    check_execution(context)?;

    match validated.status() {
        ResidentTemporalArithmeticStatus::Success => {}
        ResidentTemporalArithmeticStatus::QueryType { obligation } => {
            return Err(Error::new(
                ErrorCode::QueryType,
                format!(
                    "native temporal arithmetic type failure at obligation {}",
                    obligation.id
                ),
            ));
        }
        ResidentTemporalArithmeticStatus::TemporalRange { obligation } => {
            return Err(Error::new(
                ErrorCode::TemporalRange,
                format!(
                    "native temporal arithmetic range failure at obligation {}",
                    obligation.id
                ),
            ));
        }
    }
    if validated.relation_rows() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated temporal arithmetic result exceeded the query row budget",
        ));
    }
    let mut rows = Vec::with_capacity(validated.relation_rows());
    for row_index in 0..validated.relation_rows() {
        let mut row = Row::new();
        for (name, column) in compiled.output_names.iter().zip(validated.columns()) {
            let value = column.values.get(row_index).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated temporal arithmetic column omitted a result cell",
                )
            })?;
            row.insert(
                name.clone(),
                untrusted_result_binding(resident_temporal_arithmetic_result_value(value)?),
            );
        }
        rows.push(row);
    }

    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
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
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn resident_temporal_arithmetic_result_value(
    value: &ResidentTemporalValue,
) -> Result<ResultValue> {
    let scalar = match value {
        ResidentTemporalValue::Null => ScalarValue::Null,
        ResidentTemporalValue::Date(days) => ScalarValue::Date(*days),
        ResidentTemporalValue::LocalTime(nanos) => ScalarValue::LocalTime(*nanos),
        ResidentTemporalValue::ZonedTime {
            nanos,
            offset_seconds,
        } => ScalarValue::ZonedTime {
            nanos: *nanos,
            offset_seconds: *offset_seconds,
        },
        ResidentTemporalValue::LocalDateTime { seconds, nanos } => ScalarValue::LocalDateTime {
            seconds: *seconds,
            nanos: *nanos,
        },
        ResidentTemporalValue::ZonedDateTimeFixedOffset {
            seconds,
            nanos,
            offset_seconds,
        } => ScalarValue::ZonedDateTime {
            seconds: *seconds,
            nanos: *nanos,
            timezone: resident_fixed_offset_timezone(*offset_seconds)?,
        },
        ResidentTemporalValue::ZonedDateTimeNamed {
            seconds,
            nanos,
            timezone,
        } => ScalarValue::ZonedDateTime {
            seconds: *seconds,
            nanos: *nanos,
            timezone: Arc::from(timezone.as_str()),
        },
        ResidentTemporalValue::Duration {
            months,
            days,
            seconds,
            nanos,
        } => ScalarValue::Duration {
            months: *months,
            days: *days,
            seconds: *seconds,
            nanos: *nanos,
        },
        ResidentTemporalValue::Integer(value) => ScalarValue::Integer(*value),
        ResidentTemporalValue::Boolean(_)
        | ResidentTemporalValue::String(_)
        | ResidentTemporalValue::InvalidArgument => {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "validated temporal arithmetic result contains a non-arithmetic value",
            ));
        }
    };
    Ok(ResultValue::Scalar(scalar))
}

pub(super) fn execute_resident_temporal_value_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentTemporalValuePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    if context.max_result_rows == 0 {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident temporal value program exceeds the query row budget",
        ));
    }
    let output =
        backend.execute_temporal_value_program(&compiled.request, &context.cancellation)?;
    let output_registers = compiled.request.effective_output_registers();
    let output_kinds = compiled.request.output_kinds()?;
    if output.values.len() != compiled.output_names.len()
        || output_registers.len() != compiled.output_names.len()
        || output_kinds.len() != compiled.output_names.len()
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident temporal value program returned the wrong result column count",
        ));
    }
    let mut row = Row::new();
    for (index, (name, value)) in compiled.output_names.iter().zip(output.values).enumerate() {
        let output_register = output_registers[index];
        if !output_kinds[index].matches_value(&value) {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "resident temporal value program returned a forged output register kind or capacity",
            ));
        }
        let value = match value {
            ResidentTemporalValue::Null => ResultValue::Scalar(ScalarValue::Null),
            ResidentTemporalValue::String(value) => {
                ResultValue::Scalar(ScalarValue::String(Arc::from(value)))
            }
            ResidentTemporalValue::Date(days) => {
                ResultValue::Scalar(ScalarValue::Date(i64::from(days)))
            }
            ResidentTemporalValue::LocalTime(nanos) => {
                ResultValue::Scalar(ScalarValue::LocalTime(nanos))
            }
            ResidentTemporalValue::ZonedTime {
                nanos,
                offset_seconds,
            } => ResultValue::Scalar(ScalarValue::ZonedTime {
                nanos,
                offset_seconds,
            }),
            ResidentTemporalValue::LocalDateTime { seconds, nanos } => {
                ResultValue::Scalar(ScalarValue::LocalDateTime { seconds, nanos })
            }
            ResidentTemporalValue::ZonedDateTimeFixedOffset {
                seconds,
                nanos,
                offset_seconds,
            } => ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone: resident_fixed_offset_timezone(offset_seconds)?,
            }),
            ResidentTemporalValue::ZonedDateTimeNamed {
                seconds,
                nanos,
                timezone,
            } => ResultValue::Scalar(ScalarValue::ZonedDateTime {
                seconds,
                nanos,
                timezone: Arc::from(timezone),
            }),
            ResidentTemporalValue::Duration {
                months,
                days,
                seconds,
                nanos,
            } => ResultValue::Scalar(ScalarValue::Duration {
                months,
                days,
                seconds,
                nanos,
            }),
            ResidentTemporalValue::Integer(value) => {
                ResultValue::Scalar(ScalarValue::Integer(value))
            }
            ResidentTemporalValue::Boolean(value) => {
                ResultValue::Scalar(ScalarValue::Boolean(value))
            }
            ResidentTemporalValue::InvalidArgument => {
                let message = match compiled.request.invocations[usize::from(output_register)]
                    .function
                {
                    ResidentTemporalValueFunction::Date => {
                        "InvalidArgumentValue: date requires an ISO calendar date string"
                    }
                    ResidentTemporalValueFunction::LocalTime => {
                        "InvalidArgumentValue: localtime requires an ISO local time string"
                    }
                    ResidentTemporalValueFunction::Time => {
                        "InvalidArgumentValue: time requires an ISO time with offset"
                    }
                    ResidentTemporalValueFunction::LocalDateTime => {
                        "InvalidArgumentValue: localdatetime requires an ISO local date-time"
                    }
                    ResidentTemporalValueFunction::DateTime => {
                        "InvalidArgumentValue: datetime requires an ISO-8601 value with an offset"
                    }
                    ResidentTemporalValueFunction::Duration => {
                        "InvalidArgumentValue: duration requires ISO-8601 P notation"
                    }
                };
                return Err(Error::new(ErrorCode::QueryType, message));
            }
        };
        row.insert(name.clone(), BindingValue::Value(value));
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &[row],
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

/// A fixed-offset zone label is the public representation of a device-produced numeric offset.
/// The backend has already parsed the raw string and computed the instant; this boundary only
/// gives the canonical scalar its required stable zone label.
pub(super) fn resident_fixed_offset_timezone(offset_seconds: i32) -> Result<Arc<str>> {
    if offset_seconds == 0 {
        return Ok(Arc::from("UTC"));
    }
    let absolute = offset_seconds.unsigned_abs();
    if absolute >= 86_400 {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident temporal value program returned an invalid UTC offset",
        ));
    }
    let hour = absolute / 3_600;
    let minute = (absolute % 3_600) / 60;
    let second = absolute % 60;
    let sign = if offset_seconds < 0 { '-' } else { '+' };
    let timezone = if second == 0 {
        format!("{sign}{hour:02}:{minute:02}")
    } else {
        format!("{sign}{hour:02}:{minute:02}:{second:02}")
    };
    Ok(Arc::from(timezone))
}

pub(super) fn execute_resident_scalar_value_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentScalarValuePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    if context.max_result_rows == 0 {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident scalar program exceeds the query row budget",
        ));
    }
    let output = backend.execute_scalar_program(&compiled.request, &context.cancellation)?;
    let values = decode_resident_scalar_program(compiled, &output)?;
    let mut row = Row::new();
    for (name, value) in compiled.output_names.iter().zip(values) {
        row.insert(name.clone(), BindingValue::Value(value));
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &[row],
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

/// Executes one immutable procedure relation through the selected backend's typed row-selection
/// ABI. The host decodes output columns only after the backend row IDs, immutable fingerprints,
/// execution identity, cardinalities, provenance, and completion receipt have all validated.
pub(super) fn execute_resident_procedure_table_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentProcedureTablePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if !pinned.supports_native_procedure_table() {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend lacks native typed procedure-table selection",
        ));
    }
    const PROCEDURE_OBLIGATION_ID: u64 = 0x5052_4f43_0000_0001;
    let request = ResidentProcedureTableRequest::new(
        compiled.table.clone(),
        compiled.arguments.clone(),
        fresh_resident_execution_id(),
        ResidentExecutionObligation {
            id: PROCEDURE_OBLIGATION_ID,
            kind: ResidentObligationKind::Procedure,
            scope: ResidentObligationScope::ProcedureTable,
        },
        context
            .max_result_rows
            .min(compiled.table.row_count() as usize),
    )?;
    check_execution(context)?;
    let selected = pinned
        .execute_procedure_table(&request, &context.cancellation)?
        .validate_for_publication(&request, pinned.kind())?;
    let selected_cardinality = selected.output_cardinality();
    let selected = selected.into_selected_source_rows();
    check_execution(context)?;
    let relation = compiled.table.materialize_output_rows(&selected)?;
    let mut rows = Vec::with_capacity(relation.len());
    for values in relation {
        check_execution(context)?;
        let mut row = Row::new();
        if let Some(name) = &compiled.selected_cardinality_output {
            row.insert(
                name.clone(),
                BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(
                    i64::try_from(selected_cardinality).map_err(|_| {
                        Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "resident procedure-table cardinality exceeds signed integer output",
                        )
                    })?,
                ))),
            );
        }
        for output in &compiled.outputs {
            let value = values.get(output.output_ordinal).cloned().ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident procedure table omitted one projected output column",
                )
            })?;
            row.insert(output.name.clone(), BindingValue::Value(value));
        }
        rows.push(row);
    }
    let output_names = compiled
        .selected_cardinality_output
        .iter()
        .cloned()
        .chain(compiled.outputs.iter().map(|output| output.name.clone()))
        .collect::<Vec<_>>();
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_to_boolean_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentToBooleanPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let output = backend.execute_to_boolean(
        &ResidentToBooleanRequest {
            inputs: compiled.inputs.clone(),
        },
        &context.cancellation,
    )?;
    if output.values.len() != compiled.inputs.len() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident toBoolean pipeline returned the wrong row count",
        ));
    }
    let mut rows = Vec::with_capacity(output.values.len());
    for value in output.values {
        let value = match value {
            ResidentBooleanValue::Null => ResultValue::Scalar(ScalarValue::Null),
            ResidentBooleanValue::Boolean(value) => {
                ResultValue::Scalar(ScalarValue::Boolean(value))
            }
            ResidentBooleanValue::InvalidArgument => {
                return Err(Error::new(
                    ErrorCode::QueryType,
                    "InvalidArgumentValue: toBoolean requires a BOOLEAN or STRING",
                ));
            }
        };
        let mut row = Row::new();
        row.insert(compiled.output_name.clone(), BindingValue::Value(value));
        rows.push(row);
    }
    let graph = GraphReadView::new(context.graph);
    let columns = vec![compiled.output_name.clone()];
    let result = rows_to_result(
        &rows,
        &columns,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_boolean_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentBooleanPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let output = backend.execute_boolean_program(&compiled.request, &context.cancellation)?;
    if output.rows.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident Boolean program exceeded the result row budget",
        ));
    }
    if output
        .rows
        .iter()
        .any(|row| row.len() != compiled.output_names.len())
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident Boolean program returned an invalid final row shape",
        ));
    }
    let mut rows = Vec::with_capacity(output.rows.len());
    for values in output.rows {
        let mut row = Row::new();
        for (name, value) in compiled.output_names.iter().zip(values) {
            let value = match value {
                ResidentBooleanValue::Null => ResultValue::Scalar(ScalarValue::Null),
                ResidentBooleanValue::Boolean(value) => {
                    ResultValue::Scalar(ScalarValue::Boolean(value))
                }
                ResidentBooleanValue::InvalidArgument => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "InvalidArgumentValue: native scalar expression received incompatible values",
                    ));
                }
            };
            row.insert(name.clone(), BindingValue::Value(value));
        }
        rows.push(row);
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_quantifier_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentQuantifierPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    let has_entity_source = matches!(
        &compiled.request.source,
        ResidentQuantifierSource::VariablePathEntityList { .. }
    );
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
        || !pinned.supports_native_quantifier_program()
        || (has_entity_source && !pinned.supports_native_quantifier_entity_source())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend does not own the requested native quantifier command, entity source, and snapshot",
        ));
    }
    let raw = pinned.execute_quantifier_program(&compiled.request, &context.cancellation)?;
    let validated = raw.validate(&compiled.request, pinned.kind())?;
    check_execution(context)?;
    let (parts, entity_parts) = validated.into_entity_parts();
    if parts.rows.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident quantifier result exceeded the query row budget",
        ));
    }
    let output_names = compiled
        .request
        .program
        .outputs
        .iter()
        .map(|output| output.name.clone())
        .collect::<Vec<_>>();
    let (entity_outputs, read_dependencies) = entity_parts.map_or_else(
        || (BTreeMap::new(), Vec::new()),
        |parts| {
            (
                parts
                    .outputs
                    .into_iter()
                    .map(|output| ((output.row, output.column), output.value))
                    .collect::<BTreeMap<_, _>>(),
                parts.read_dependencies,
            )
        },
    );
    let mut entity_outputs = entity_outputs;
    let mut rows = Vec::with_capacity(parts.rows.len());
    for (row_index, values) in parts.rows.into_iter().enumerate() {
        if values.len() != output_names.len() {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "validated resident quantifier output width changed during publication",
            ));
        }
        let mut row = Row::new();
        for (column_index, (name, value)) in output_names.iter().zip(values).enumerate() {
            let coordinate = (
                u32::try_from(row_index).map_err(|_| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier row is not addressable",
                    )
                })?,
                u16::try_from(column_index).map_err(|_| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier column is not addressable",
                    )
                })?,
            );
            let binding = entity_outputs.remove(&coordinate).map_or_else(
                || decode_resident_quantifier_value(value).map(untrusted_result_binding),
                |entities| decode_resident_quantifier_entity_list(entities, context.graph),
            )?;
            row.insert(name.clone(), binding);
        }
        rows.push(row);
    }
    if !entity_outputs.is_empty() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated resident quantifier entity output was not published",
        ));
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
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
    for dependency in read_dependencies {
        match dependency.entity {
            ResidentQuantifierEntityHandle::Node(handle) => {
                let node = context.graph.node_dense(handle.0).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier read a deleted node",
                    )
                })?;
                dependencies
                    .entities
                    .insert(EntityDependency::Node(node.id()), node.revision());
            }
            ResidentQuantifierEntityHandle::Relationship(handle) => {
                let relationship = context.graph.edge_dense(handle.0).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier read a deleted relationship",
                    )
                })?;
                dependencies.entities.insert(
                    EntityDependency::Relationship(relationship.id()),
                    relationship.revision(),
                );
            }
        }
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn decode_resident_quantifier_entity_list(
    value: ResidentQuantifierEntityList,
    graph: &GraphStore,
) -> Result<BindingValue> {
    value
        .values
        .into_iter()
        .map(|entity| match entity {
            ResidentQuantifierEntityHandle::Node(handle) => {
                graph.node_dense(handle.0).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier returned a deleted node",
                    )
                })?;
                Ok(BindingValue::Node(handle.0))
            }
            ResidentQuantifierEntityHandle::Relationship(handle) => {
                graph.edge_dense(handle.0).ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated resident quantifier returned a deleted relationship",
                    )
                })?;
                Ok(BindingValue::Relationship(handle.0))
            }
        })
        .collect::<Result<SharedList>>()
        .map(BindingValue::List)
}

pub(super) fn decode_resident_quantifier_value(
    value: ResidentQuantifierValue,
) -> Result<ResultValue> {
    Ok(match value {
        ResidentQuantifierValue::Null => ResultValue::Scalar(ScalarValue::Null),
        ResidentQuantifierValue::Boolean(value) => ResultValue::Scalar(ScalarValue::Boolean(value)),
        ResidentQuantifierValue::Integer(value) => ResultValue::Scalar(ScalarValue::Integer(value)),
        ResidentQuantifierValue::Float(value) => {
            ResultValue::Scalar(ScalarValue::Float(OrderedFloat(f64::from_bits(value))))
        }
        ResidentQuantifierValue::String(value) => {
            ResultValue::Scalar(ScalarValue::String(Arc::from(value)))
        }
        ResidentQuantifierValue::List(values) => ResultValue::List(
            values
                .into_iter()
                .map(decode_resident_quantifier_value)
                .collect::<Result<Vec<_>>>()?,
        ),
        ResidentQuantifierValue::Map(entries) => ResultValue::Map(
            entries
                .into_iter()
                .map(|(key, value)| Ok((key, decode_resident_quantifier_value(value)?)))
                .collect::<Result<BTreeMap<_, _>>>()?,
        ),
    })
}

pub(super) fn execute_resident_segmented_aggregation_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentSegmentedAggregationPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let pinned = backend.pin_project(context.project_id)?;
    if pinned.resident_bookmark(context.project_id) != Some(context.bookmark)
        || pinned.resident_graph_revision(context.project_id) != Some(context.graph.revision())
    {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "resident segmented aggregation backend does not own the requested canonical snapshot",
        ));
    }
    if compiled.request.program.as_ref().is_some_and(|program| {
        program.catalog_generation != context.binding_catalog.optimizer_generation()
    }) {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "sealed segmented aggregation targets a stale catalog generation",
        ));
    }
    if !pinned.supports_native_segmented_aggregation() {
        return Err(Error::new(
            ErrorCode::GpuAdmissionFailure,
            "pinned backend lost native segmented-aggregation capability",
        ));
    }

    check_execution(context)?;
    let raw = pinned.execute_segmented_aggregation(&compiled.request, &context.cancellation)?;
    let validated = raw.validate_for_publication(&compiled.request, pinned.kind())?;
    check_execution(context)?;
    let (relation, graph_read_dependencies) = validated.into_relation_and_graph_read_dependencies();
    if relation.row_count as usize > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated segmented aggregation exceeded the query result-row budget",
        ));
    }

    let width = relation.column_count as usize;
    let output_names = compiled
        .outputs
        .iter()
        .map(|output| output.name.clone())
        .collect::<Vec<_>>();
    let graph = GraphReadView::new(context.graph);
    let mut rows = Vec::with_capacity(relation.row_count as usize);
    for row_index in 0..relation.row_count as usize {
        let row_start = row_index.checked_mul(width).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "segmented aggregation result row offset overflow",
            )
        })?;
        let mut row = Row::new();
        let decode_column = |column: u16| -> Result<ResultValue> {
            let cell_index = row_start
                .checked_add(column as usize)
                .filter(|index| *index < relation.top_level_cell_count())
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "segmented aggregation output mapping is outside the validated relation",
                    )
                })?;
            decode_segmented_aggregation_cell(&relation, cell_index, &graph)
        };
        for output in &compiled.outputs {
            // A container output is assembled on the host from its component device columns; the
            // device only ever produced the scalar/aggregate components (see the segmented-graph
            // compiler), which is what keeps the Metal program's packet well-formed.
            let value = match &output.container {
                Some(container) => {
                    let mut elements = Vec::with_capacity(container.entries.len());
                    for entry in &container.entries {
                        elements.push((entry.key.clone(), decode_column(entry.relation_column)?));
                    }
                    match container.kind {
                        SegmentedContainerKind::List => ResultValue::List(
                            elements.into_iter().map(|(_, value)| value).collect(),
                        ),
                        SegmentedContainerKind::Map => {
                            let mut map = BTreeMap::new();
                            for (key, value) in elements {
                                let key = key.ok_or_else(|| {
                                    Error::internal(
                                        "segmented map container entry is missing its key",
                                    )
                                })?;
                                map.insert(key, value);
                            }
                            ResultValue::Map(map)
                        }
                    }
                }
                None => decode_column(output.relation_column)?,
            };
            row.insert(output.name.clone(), untrusted_result_binding(value));
        }
        rows.push(row);
    }

    let result = rows_to_result(
        &rows,
        &output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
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
    for dependency in graph_read_dependencies.into_iter().flatten() {
        record_resident_segmented_graph_dependency(dependency, plan, context, &mut dependencies)?;
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn record_resident_segmented_graph_dependency(
    dependency: ResidentSegmentedGraphReadDependency,
    plan: &PhysicalPlan,
    context: &ExecutionContext<'_>,
    dependencies: &mut TransactionDependencies,
) -> Result<()> {
    match dependency {
        ResidentSegmentedGraphReadDependency::Node(id) => {
            let node = context.graph.node(NodeId(id)).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented graph source selected a missing canonical node",
                )
            })?;
            if !plan.read_layers.contains_layer(node.layer()) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented graph source selected a node outside visible layers",
                ));
            }
            dependencies
                .entities
                .insert(EntityDependency::Node(node.id()), node.revision());
        }
        ResidentSegmentedGraphReadDependency::Relationship(id) => {
            let edge = context.graph.edge(EdgeId(id)).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented graph source selected a missing canonical relationship",
                )
            })?;
            if !plan.read_layers.contains_layer(edge.layer()) {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented graph source selected a relationship outside visible layers",
                ));
            }
            dependencies
                .entities
                .insert(EntityDependency::Relationship(edge.id()), edge.revision());
        }
    }
    Ok(())
}

pub(super) fn execute_resident_boolean_aggregate_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentBooleanAggregatePlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    let output =
        backend.execute_boolean_aggregate_program(&compiled.request, &context.cancellation)?;
    if output.rows.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident Boolean aggregate program exceeded the result row budget",
        ));
    }
    if output
        .rows
        .iter()
        .any(|row| row.len() != compiled.output_names.len())
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident Boolean aggregate program returned an invalid final row shape",
        ));
    }
    let mut rows = Vec::with_capacity(output.rows.len());
    for values in output.rows {
        let mut row = Row::new();
        for (name, value) in compiled.output_names.iter().zip(values) {
            let value = match value {
                ResidentBooleanValue::Null => ResultValue::Scalar(ScalarValue::Null),
                ResidentBooleanValue::Boolean(value) => {
                    ResultValue::Scalar(ScalarValue::Boolean(value))
                }
                ResidentBooleanValue::InvalidArgument => {
                    return Err(Error::new(
                        ErrorCode::QueryType,
                        "InvalidArgumentValue: native Boolean aggregate received incompatible values",
                    ));
                }
            };
            row.insert(name.clone(), BindingValue::Value(value));
        }
        rows.push(row);
    }
    let graph = GraphReadView::new(context.graph);
    let result = rows_to_result(
        &rows,
        &compiled.output_names,
        &graph,
        context.bookmark,
        StatementStats::default(),
        context.max_batch_rows,
        stream.take(),
    )?;
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    Ok(ExecutionOutput {
        result,
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_vector_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentVectorPlan,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    check_execution(context)?;
    for predicate in &compiled.selection.predicates {
        if !context.graph.node_property_is_integer(predicate.property) {
            return Err(Error::new(
                ErrorCode::GpuAdmissionFailure,
                "resident vector candidate filter is not an integer device column",
            ));
        }
    }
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
        resident_backend: None,
        allow_context_backend: true,
        existential_subquery_depth: 0,
        existential_plans: std::collections::HashMap::new(),
        initial_scan_cap: None,
    };
    let mut rows = vector_search_with_selection(
        vec![Row::new()],
        &compiled.search,
        compiled.access,
        Some(&compiled.selection),
        None,
        &mut state,
        context,
    )?;
    state.scope_columns.insert(compiled.search.variable.clone());
    state
        .scope_columns
        .insert(compiled.search.score_variable.clone());
    if rows.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "vector query row budget exceeded",
        ));
    }
    for operator in &compiled.trailing {
        check_execution(context)?;
        rows = apply_operator(operator, rows, &mut state, context, None)?;
        if rows.len() > context.max_result_rows {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "vector query row budget exceeded",
            ));
        }
    }
    let graph = GraphReadView::new(context.graph);
    let output_stream = stream.take();
    let result = rows_to_result(
        &rows,
        &state.final_columns,
        &graph,
        context.bookmark,
        state.stats,
        context.max_batch_rows,
        output_stream,
    )?;
    Ok(ExecutionOutput {
        result,
        graph_mutations: state.mutations,
        temporal_mutations: state.temporal_mutations,
        dependencies: state.dependencies,
        administrative: state.administrative,
        vector_searches: state.vector_searches,
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_group_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let grouping = compiled
        .grouping
        .as_ref()
        .ok_or_else(|| Error::internal("resident grouping request is absent"))?;
    let reductions = backend.execute_node_group_pipelines(
        grouping,
        &compiled.additional_groupings,
        &context.cancellation,
    )?;
    if reductions.len() != 1 + compiled.additional_groupings.len() {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident backend omitted an aligned grouping reduction",
        ));
    }
    for next in reductions.iter().skip(1) {
        if next.len() != reductions[0].len()
            || next
                .iter()
                .zip(&reductions[0])
                .any(|(next, first)| next.key != first.key || next.rows != first.rows)
        {
            return Err(Error::new(
                ErrorCode::CorruptStorage,
                "aligned resident reductions returned different grouping rows",
            ));
        }
    }
    let groups = &reductions[0];
    if groups.len() > context.max_result_rows {
        return Err(Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident grouping exceeded the query row budget",
        ));
    }
    let mut columns = Vec::with_capacity(compiled.outputs.len());
    for output in &compiled.outputs {
        let values = match output.source {
            ResidentOutputSource::GroupKey => groups
                .iter()
                .map(|group| {
                    ResultValue::Scalar(group.key.map_or(ScalarValue::Null, ScalarValue::Integer))
                })
                .collect::<Vec<_>>(),
            ResidentOutputSource::GroupAggregate(index) => reductions
                .get(index as usize)
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "resident grouping omitted a compiled reduction",
                    )
                })?
                .iter()
                .map(|group| ResultValue::Scalar(group.value.clone().unwrap_or(ScalarValue::Null)))
                .collect::<Vec<_>>(),
            ResidentOutputSource::Node(_)
            | ResidentOutputSource::Relationship
            | ResidentOutputSource::Integer(_, _)
            | ResidentOutputSource::Property(_, _)
            | ResidentOutputSource::PropertyIsNull(_)
            | ResidentOutputSource::TemporalSample
            | ResidentOutputSource::TemporalTime
            | ResidentOutputSource::TemporalValue
            | ResidentOutputSource::TemporalBucket
            | ResidentOutputSource::TemporalBucketStart
            | ResidentOutputSource::TemporalBucketEnd => {
                return Err(Error::internal(
                    "row output reached the resident grouping pipeline",
                ));
            }
        };
        columns.push(ResultColumn {
            name: output.name.clone(),
            value_type: result_values_type(&values),
            values,
        });
    }
    let schema = columns
        .iter()
        .map(|column| (column.name.clone(), column.value_type.clone()))
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..groups.len()).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(groups.len());
        let batch = ResultBatch {
            row_count: end - start,
            columns: columns
                .iter()
                .map(|column| ResultColumn {
                    name: column.name.clone(),
                    value_type: column.value_type.clone(),
                    values: column.values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    // Every graph scan is bound with at least one predicate stamp (full scan, label, type, or
    // property), and standalone publication advances the project authority revision plus every
    // materialized stamp on each graph write. Those stamps already fence the complete aggregate
    // snapshot. Enumerating every visible node and edge here added no stronger conflict check; it
    // rebuilt an O(N+E) BTreeMap after the backend had reduced the query to one row, dominating
    // both latency and transient memory on large graphs.
    debug_assert!(
        !plan.dependencies.is_empty(),
        "resident graph grouping must retain a predicate dependency fence"
    );
    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn execute_resident_temporal_plan(
    plan: &PhysicalPlan,
    compiled: &CompiledResidentPlan,
    backend: &dyn ExecutionBackend,
    context: &ExecutionContext<'_>,
    stream: &mut Option<&mut dyn FnMut(ExecutionStreamItem) -> Result<()>>,
) -> Result<ExecutionOutput> {
    let request = compiled
        .temporal
        .as_ref()
        .ok_or_else(|| Error::internal("resident temporal request is absent"))?;
    let temporal = backend.execute_temporal_pipeline(request, &context.cancellation)?;
    let row_count = temporal.start_rows.len();
    let expansion_lengths_valid = if request.input.expansion.is_some() {
        temporal.edge_rows.len() == row_count && temporal.end_rows.len() == row_count
    } else {
        temporal.edge_rows.is_empty() && temporal.end_rows.is_empty()
    };
    let bucket_lengths_valid = if request.window.is_some() {
        temporal.bucket_starts_nanos.len() == row_count
            && temporal.bucket_ends_nanos.len() == row_count
    } else {
        temporal.bucket_starts_nanos.is_empty() && temporal.bucket_ends_nanos.is_empty()
    };
    if row_count > context.max_result_rows
        || temporal.event_times_nanos.len() != row_count
        || temporal.values.len() != row_count
        || temporal.validity.len() != row_count
        || !expansion_lengths_valid
        || !bucket_lengths_valid
    {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "resident temporal pipeline returned columns with different lengths",
        ));
    }
    let graph = GraphReadView::new(context.graph);
    let mut columns = Vec::with_capacity(compiled.outputs.len());
    for output in &compiled.outputs {
        let values = match output.source {
            ResidentOutputSource::Node(binding) => {
                let rows = match binding {
                    ResidentNodeBinding::Start => &temporal.start_rows,
                    ResidentNodeBinding::Intermediate(_) => {
                        return Err(Error::internal(
                            "resident temporal pipeline cannot materialize an intermediate path node",
                        ));
                    }
                    ResidentNodeBinding::End => &temporal.end_rows,
                };
                rows.iter()
                    .map(|dense| materialize_node(&graph, *dense).map(ResultValue::Node))
                    .collect::<Result<Vec<_>>>()?
            }
            ResidentOutputSource::Relationship => temporal
                .edge_rows
                .iter()
                .map(|dense| materialize_edge(&graph, *dense).map(ResultValue::Relationship))
                .collect::<Result<Vec<_>>>()?,
            ResidentOutputSource::Integer(binding, property)
            | ResidentOutputSource::Property(binding, property) => {
                let rows = match binding {
                    ResidentNodeBinding::Start => &temporal.start_rows,
                    ResidentNodeBinding::Intermediate(_) => {
                        return Err(Error::internal(
                            "resident temporal pipeline cannot materialize an intermediate path node",
                        ));
                    }
                    ResidentNodeBinding::End => &temporal.end_rows,
                };
                rows.iter()
                    .map(|dense| {
                        graph
                            .node_dense(*dense)
                            .and_then(|node| node.property(property))
                            .map_or(
                                Ok(ResultValue::Scalar(ScalarValue::Null)),
                                ResultValue::from_property,
                            )
                    })
                    .collect::<Result<Vec<_>>>()?
            }
            ResidentOutputSource::PropertyIsNull(_) => {
                return Err(Error::internal(
                    "row Boolean output reached the resident temporal pipeline",
                ));
            }
            ResidentOutputSource::TemporalSample => temporal
                .event_times_nanos
                .iter()
                .copied()
                .zip(temporal.values.iter().copied())
                .zip(temporal.validity.iter().copied())
                .map(|((time, value), valid)| {
                    ResultValue::Map(BTreeMap::from([
                        (
                            "time".to_owned(),
                            ResultValue::Scalar(ScalarValue::Integer(time)),
                        ),
                        (
                            "value".to_owned(),
                            ResultValue::Scalar(if valid == 0 {
                                ScalarValue::Null
                            } else {
                                ScalarValue::Integer(value)
                            }),
                        ),
                    ]))
                })
                .collect(),
            ResidentOutputSource::TemporalTime => temporal
                .event_times_nanos
                .iter()
                .map(|time| ResultValue::Scalar(ScalarValue::Integer(*time)))
                .collect(),
            ResidentOutputSource::TemporalValue => temporal
                .values
                .iter()
                .zip(&temporal.validity)
                .map(|(value, valid)| {
                    ResultValue::Scalar(if *valid == 0 {
                        ScalarValue::Null
                    } else {
                        ScalarValue::Integer(*value)
                    })
                })
                .collect(),
            ResidentOutputSource::TemporalBucket => temporal
                .bucket_starts_nanos
                .iter()
                .zip(&temporal.bucket_ends_nanos)
                .map(|(start, end)| {
                    ResultValue::Map(BTreeMap::from([
                        (
                            "start".to_owned(),
                            ResultValue::Scalar(ScalarValue::Integer(*start)),
                        ),
                        (
                            "end".to_owned(),
                            ResultValue::Scalar(ScalarValue::Integer(*end)),
                        ),
                    ]))
                })
                .collect(),
            ResidentOutputSource::TemporalBucketStart => temporal
                .bucket_starts_nanos
                .iter()
                .map(|start| ResultValue::Scalar(ScalarValue::Integer(*start)))
                .collect(),
            ResidentOutputSource::TemporalBucketEnd => temporal
                .bucket_ends_nanos
                .iter()
                .map(|end| ResultValue::Scalar(ScalarValue::Integer(*end)))
                .collect(),
            ResidentOutputSource::GroupKey | ResidentOutputSource::GroupAggregate(_) => {
                return Err(Error::internal(
                    "resident grouping output reached the temporal pipeline",
                ));
            }
        };
        columns.push(ResultColumn {
            name: output.name.clone(),
            value_type: result_values_type(&values),
            values,
        });
    }
    let schema = columns
        .iter()
        .map(|column| (column.name.clone(), column.value_type.clone()))
        .collect::<Vec<_>>();
    if let Some(emit) = stream.as_deref_mut() {
        emit(ExecutionStreamItem::Schema(schema.clone()))?;
    }
    let mut batches = Vec::new();
    let batch_rows = context.max_batch_rows.max(1);
    for start in (0..row_count).step_by(batch_rows) {
        check_execution(context)?;
        let end = start.saturating_add(batch_rows).min(row_count);
        let batch = ResultBatch {
            row_count: end - start,
            columns: columns
                .iter()
                .map(|column| ResultColumn {
                    name: column.name.clone(),
                    value_type: column.value_type.clone(),
                    values: column.values[start..end].to_vec(),
                })
                .collect(),
        };
        if let Some(emit) = stream.as_deref_mut() {
            emit(ExecutionStreamItem::Batch(batch))?;
        } else {
            batches.push(batch);
        }
    }
    let mut dependencies = TransactionDependencies::default();
    for dependency in &plan.dependencies {
        let version = context
            .predicate_versions
            .get(dependency)
            .copied()
            .unwrap_or(context.bookmark.index);
        dependencies.predicates.insert(dependency.clone(), version);
    }
    for dense in temporal.start_rows.iter().chain(&temporal.end_rows) {
        let node = context.graph.node_dense(*dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "resident temporal pipeline selected a deleted node",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Node(node.id()), node.revision());
    }
    Ok(ExecutionOutput {
        result: QueryResult {
            schema,
            batches,
            bookmark: context.bookmark,
            statistics: StatementStats::default(),
            truncated: false,
        },
        graph_mutations: Vec::new(),
        temporal_mutations: Vec::new(),
        dependencies,
        administrative: None,
        vector_searches: Vec::new(),
        runtime_replans: 0,
    })
}

pub(super) fn resident_sort_positions(
    rows: &[Row],
    items: &[SortItem],
    limit: Option<usize>,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<Option<Vec<u32>>> {
    let Some(backend) = current_backend(state, context) else {
        return Ok(None);
    };
    if items.is_empty() {
        return Ok(None);
    }
    let requested_descriptor_bytes = items
        .len()
        .checked_mul(std::mem::size_of::<ResidentSortKey>())
        .ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "resident sort-key descriptor size overflow",
            )
        })?;
    let mut host_scratch = backend.reserve_query_scratch(requested_descriptor_bytes)?;
    let mut keys = Vec::new();
    keys.try_reserve_exact(items.len()).map_err(|_| {
        Error::new(
            ErrorCode::ResultBudgetExceeded,
            "resident sort-key descriptors exceed the query memory budget",
        )
    })?;
    let descriptor_bytes = keys
        .capacity()
        .checked_mul(std::mem::size_of::<ResidentSortKey>())
        .ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "resident sort-key descriptor capacity overflow",
            )
        })?;
    host_scratch.resize(descriptor_bytes)?;
    if let [item] = items
        && let Expression::Property(source, property_name) = &item.expression
        && let Expression::Variable(variable) = source.as_ref()
        && let Some(property) = state.graph.property(property_name)
        && context.graph.node_property_is_integer(property)
    {
        let requested_row_bytes = rows
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|bytes| descriptor_bytes.checked_add(bytes))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "resident sort row-selection size overflow",
                )
            })?;
        host_scratch.resize(requested_row_bytes)?;
        let mut dense_rows = Vec::new();
        dense_rows.try_reserve_exact(rows.len()).map_err(|_| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "resident sort row selection exceeds the query memory budget",
            )
        })?;
        let retained_row_bytes = dense_rows
            .capacity()
            .checked_mul(std::mem::size_of::<u32>())
            .and_then(|bytes| descriptor_bytes.checked_add(bytes))
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "resident sort row-selection capacity overflow",
                )
            })?;
        host_scratch.resize(retained_row_bytes)?;
        let mut resident = true;
        for row in rows {
            let Some(BindingValue::Node(dense)) = row.get(variable) else {
                resident = false;
                break;
            };
            dense_rows.push(*dense);
        }
        if resident {
            keys.push(ResidentSortKey {
                source: ResidentSortSource::NodeProperty {
                    rows: dense_rows,
                    property,
                },
                descending: !item.ascending,
                nulls_first: !item.ascending,
            });
        } else {
            host_scratch.resize(descriptor_bytes)?;
        }
    }
    if keys.is_empty() {
        for item in items {
            let column = materialized_order_column(
                rows,
                &item.expression,
                state,
                context,
                &mut host_scratch,
            )?;
            keys.push(ResidentSortKey {
                source: ResidentSortSource::Materialized(column),
                descending: !item.ascending,
                nulls_first: !item.ascending,
            });
        }
    }
    let result = backend.sort_rows(
        &ResidentSortRequest {
            project: context.project_id,
            row_count: rows.len(),
            keys,
            limit,
        },
        &context.cancellation,
    )?;
    Ok(Some(result.positions))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn builtin_resident_graph_procedure(
    rows: Vec<Row>,
    call: &CallClause,
    signature: &ProcedureSignature,
    name: &str,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    backend: &dyn ExecutionBackend,
) -> Result<Vec<Row>> {
    let selected_columns = selected_procedure_columns(call, signature);
    let mut output = Vec::new();
    for (input_index, input) in rows.into_iter().enumerate() {
        if input_index.is_multiple_of(256) {
            check_execution(context)?;
        }
        let procedure = match name {
            "graph.degree" => ResidentGraphProcedure::Degree,
            "graph.bfs" => ResidentGraphProcedure::BreadthFirst {
                source_dense: procedure_dense_argument(&call.arguments[0], &input, state, context)?,
            },
            "graph.dfs" => ResidentGraphProcedure::DepthFirst {
                source_dense: procedure_dense_argument(&call.arguments[0], &input, state, context)?,
            },
            "graph.shortestpath" => ResidentGraphProcedure::ShortestPath {
                source_dense: procedure_dense_argument(&call.arguments[0], &input, state, context)?,
                target_dense: procedure_dense_argument(&call.arguments[1], &input, state, context)?,
            },
            "graph.dijkstra" => {
                let source_dense =
                    procedure_dense_argument(&call.arguments[0], &input, state, context)?;
                dijkstra_weight_property(call, &input, state, context)?.map_or(
                    ResidentGraphProcedure::DijkstraUnit { source_dense },
                    |weight_property| ResidentGraphProcedure::DijkstraWeighted {
                        source_dense,
                        weight_property,
                    },
                )
            }
            "graph.wcc" => ResidentGraphProcedure::WeaklyConnectedComponents,
            "graph.scc" => ResidentGraphProcedure::StronglyConnectedComponents,
            "graph.louvain" => ResidentGraphProcedure::Louvain,
            "graph.pagerank" => {
                let config = page_rank_config(call, &input, state, context)?;
                ResidentGraphProcedure::PageRank {
                    damping: config.damping,
                    tolerance: config.tolerance,
                    max_iterations: config.max_iterations,
                }
            }
            "graph.trianglecount" => ResidentGraphProcedure::TriangleCount,
            "graph.clusteringcoefficient" => ResidentGraphProcedure::ClusteringCoefficient,
            "graph.kcore" => ResidentGraphProcedure::KCore,
            _ => {
                return Err(Error::internal(
                    "resident graph procedure dispatch is inconsistent",
                ));
            }
        };
        let result = backend.execute_graph_procedure(
            &ResidentGraphProcedureRequest {
                project: context.project_id,
                layers: state.read_layers,
                procedure,
                max_output_rows: context.max_result_rows.saturating_sub(output.len()),
                deadline: context.deadline,
            },
            &context.cancellation,
        )?;
        let fields = resident_procedure_fields(result)?;
        if fields.len() > context.max_result_rows.saturating_sub(output.len()) {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "graph procedure result exceeds the query row budget",
            ));
        }
        for fields in fields {
            let mut row = input.clone();
            for (source, alias) in &selected_columns {
                let value = fields
                    .iter()
                    .find_map(|(name, value)| (*name == source.as_str()).then(|| value.clone()))
                    .ok_or_else(|| Error::internal("procedure output column is absent"))?;
                row.insert(alias.clone(), value);
            }
            output.push(row);
        }
    }
    check_execution(context)?;
    Ok(output)
}

#[allow(clippy::too_many_lines)]
pub(super) fn resident_procedure_fields(
    result: ResidentGraphProcedureResult,
) -> Result<Vec<ProcedureFields>> {
    match result {
        ResidentGraphProcedureResult::Degree {
            node_rows,
            out_degree,
            in_degree,
        } => {
            if node_rows.len() != out_degree.len() || node_rows.len() != in_degree.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident degree columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(out_degree)
                .zip(in_degree)
                .map(|((node, outgoing), incoming)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("outDegree", integer_binding(outgoing as usize)?),
                        ("inDegree", integer_binding(incoming as usize)?),
                        (
                            "degree",
                            integer_binding_u64(u64::from(outgoing) + u64::from(incoming))?,
                        ),
                    ])
                })
                .collect()
        }
        ResidentGraphProcedureResult::BreadthFirst {
            node_rows,
            distance,
        } => {
            if node_rows.len() != distance.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident BFS columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(distance)
                .map(|(node, distance)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("distance", integer_binding(distance as usize)?),
                    ])
                })
                .collect()
        }
        ResidentGraphProcedureResult::DepthFirst { node_rows, order } => {
            if node_rows.len() != order.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident DFS columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(order)
                .map(|(node, order)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("order", integer_binding(order as usize)?),
                    ])
                })
                .collect()
        }
        ResidentGraphProcedureResult::ShortestPath {
            node_rows,
            edge_rows,
            cost,
        } => {
            if node_rows.is_empty() && edge_rows.is_empty() && cost == 0 {
                return Ok(Vec::new());
            }
            if node_rows.is_empty()
                || edge_rows.len().saturating_add(1) != node_rows.len()
                || usize::try_from(cost).ok() != Some(edge_rows.len())
            {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident shortest path has an invalid shape",
                ));
            }
            Ok(vec![vec![
                (
                    "path",
                    BindingValue::Path {
                        nodes: node_rows,
                        relationships: edge_rows,
                    },
                ),
                ("cost", integer_binding(cost as usize)?),
            ]])
        }
        ResidentGraphProcedureResult::Dijkstra {
            node_rows,
            cost,
            predecessor,
        } => {
            if node_rows.len() != cost.len() || node_rows.len() != predecessor.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident Dijkstra columns have different lengths",
                ));
            }
            Ok(node_rows
                .into_iter()
                .zip(cost)
                .zip(predecessor)
                .map(|((node, cost), predecessor)| {
                    vec![
                        ("node", BindingValue::Node(node)),
                        ("cost", float_binding(cost)),
                        (
                            "predecessor",
                            predecessor.map_or(BindingValue::Null, BindingValue::Node),
                        ),
                    ]
                })
                .collect())
        }
        ResidentGraphProcedureResult::Components {
            node_rows,
            component,
        } => {
            if node_rows.len() != component.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident component columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(component)
                .map(|(node, component)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("component", integer_binding(component as usize)?),
                    ])
                })
                .collect()
        }
        ResidentGraphProcedureResult::Louvain {
            node_rows,
            community,
        } => {
            if node_rows.len() != community.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident Louvain columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(community)
                .map(|(node, community)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("community", integer_binding(community as usize)?),
                    ])
                })
                .collect()
        }
        ResidentGraphProcedureResult::PageRank { node_rows, score } => {
            if node_rows.len() != score.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident PageRank columns have different lengths",
                ));
            }
            Ok(node_rows
                .into_iter()
                .zip(score)
                .map(|(node, score)| {
                    vec![
                        ("node", BindingValue::Node(node)),
                        ("score", float_binding(score)),
                    ]
                })
                .collect())
        }
        ResidentGraphProcedureResult::TriangleCount { count } => {
            Ok(vec![vec![("triangleCount", integer_binding_u64(count)?)]])
        }
        ResidentGraphProcedureResult::ClusteringCoefficient {
            node_rows,
            coefficient,
        } => {
            if node_rows.len() != coefficient.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident clustering-coefficient columns have different lengths",
                ));
            }
            Ok(node_rows
                .into_iter()
                .zip(coefficient)
                .map(|(node, coefficient)| {
                    vec![
                        ("node", BindingValue::Node(node)),
                        ("coefficient", float_binding(coefficient)),
                    ]
                })
                .collect())
        }
        ResidentGraphProcedureResult::KCore { node_rows, core } => {
            if node_rows.len() != core.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "resident k-core columns have different lengths",
                ));
            }
            node_rows
                .into_iter()
                .zip(core)
                .map(|(node, core)| {
                    Ok(vec![
                        ("node", BindingValue::Node(node)),
                        ("core", integer_binding(core as usize)?),
                    ])
                })
                .collect()
        }
    }
}

pub(super) fn render_pattern_comprehension_item(
    item: &CompiledResidentPatternComprehensionItem,
    path: &crate::execution::ResidentVariablePath,
    context: &ExecutionContext<'_>,
) -> Result<BindingValue> {
    match item {
        CompiledResidentPatternComprehensionItem::Path => Ok(BindingValue::Path {
            nodes: path.nodes.clone(),
            relationships: path.relationships.clone(),
        }),
        CompiledResidentPatternComprehensionItem::EndNodeProperty { property } => {
            let dense = path.end().ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated one-hop pattern comprehension omitted its endpoint",
                )
            })?;
            let node = context.graph.node_dense(dense).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated pattern comprehension selected a deleted endpoint",
                )
            })?;
            property.map_or(
                Ok(BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))),
                |property| {
                    node.property(property).map_or(
                        Ok(BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))),
                        |value| ResultValue::from_property(value).map(BindingValue::Value),
                    )
                },
            )
        }
        CompiledResidentPatternComprehensionItem::RelationshipProperty { property } => {
            let [dense] = path.relationships.as_slice() else {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "validated fixed-hop pattern comprehension published a non-singleton relationship trail",
                ));
            };
            let relationship = context.graph.edge_dense(*dense).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated pattern comprehension selected a deleted relationship",
                )
            })?;
            property.map_or(
                Ok(BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))),
                |property| {
                    relationship.property(property).map_or(
                        Ok(BindingValue::Value(ResultValue::Scalar(ScalarValue::Null))),
                        |value| ResultValue::from_property(value).map(BindingValue::Value),
                    )
                },
            )
        }
    }
}

pub(super) fn variable_path_publication_node(
    publication: &crate::execution::ResidentVariablePathPublicationRow,
    position: CompiledResidentVariablePathNodePosition,
) -> Result<Option<u32>> {
    match position {
        CompiledResidentVariablePathNodePosition::Start => Ok(Some(publication.start)),
        CompiledResidentVariablePathNodePosition::BoundTerminal => {
            publication.bound_terminal.map(Some).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated variable path omitted its retained bound terminal",
                )
            })
        }
        CompiledResidentVariablePathNodePosition::SegmentEnd(segment) => {
            let Some(path) = publication.path.as_ref() else {
                return Ok(None);
            };
            let boundary = path
                .segment_relationship_ends
                .get(segment as usize)
                .copied()
                .ok_or_else(|| {
                    Error::new(
                        ErrorCode::CorruptStorage,
                        "validated variable path omitted an intermediate segment boundary",
                    )
                })? as usize;
            path.nodes.get(boundary).copied().map(Some).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated variable-path segment boundary exceeds its node trail",
                )
            })
        }
        CompiledResidentVariablePathNodePosition::End => {
            Ok(publication.path.as_ref().and_then(|path| path.end()))
        }
    }
}

#[cfg(test)]
mod resident_procedure_field_tests {
    use super::*;

    #[test]
    fn resident_degree_total_does_not_saturate_at_u32() -> Result<()> {
        let [fields] = resident_procedure_fields(ResidentGraphProcedureResult::Degree {
            node_rows: vec![7],
            out_degree: vec![u32::MAX],
            in_degree: vec![u32::MAX],
        })?
        .try_into()
        .map_err(|_| Error::internal("degree field test returned the wrong row count"))?;
        let Some(("degree", BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(total))))) =
            fields.get(3)
        else {
            return Err(Error::internal(
                "degree field test returned the wrong shape",
            ));
        };
        assert_eq!(*total, i64::from(u32::MAX) * 2);
        Ok(())
    }
}

#[cfg(test)]
mod resident_nullable_output_tests {
    use super::*;
    use crate::execution::ResidentNullableRelationSlot;

    fn decode_with_graph(
        column: &ResidentNullableRelationOutputColumn,
        position: usize,
        graph: &GraphStore,
    ) -> Result<ResultValue> {
        resident_nullable_output_value(
            column,
            position,
            column.source_rows()[position],
            &GraphReadView::new(graph),
        )
    }

    fn decode(
        column: &ResidentNullableRelationOutputColumn,
        position: usize,
    ) -> Result<ResultValue> {
        let graph = GraphStore::default();
        decode_with_graph(column, position, &graph)
    }

    fn decoded_type(
        column: &ResidentNullableRelationOutputColumn,
        graph: &GraphStore,
    ) -> Result<ColumnType> {
        let graph = GraphReadView::new(graph);
        let values = column
            .source_rows()
            .iter()
            .copied()
            .enumerate()
            .map(|(position, dense)| {
                resident_nullable_output_value(column, position, dense, &graph)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(result_values_type(&values))
    }

    fn nullable_fixture_graph() -> Result<(GraphStore, u32, u32, RelationshipTypeId)> {
        let graph = GraphStore::default();
        let relationship_type = graph.catalog_mut().intern_relationship_type("LINK")?;
        let source = graph.insert_node(NodeInput {
            id: NodeId(1),
            layer: Layer::Observed,
            revision: 1,
            labels: Vec::new(),
            properties: Vec::new(),
        })?;
        graph.insert_node(NodeInput {
            id: NodeId(2),
            layer: Layer::Observed,
            revision: 2,
            labels: Vec::new(),
            properties: Vec::new(),
        })?;
        let relationship = graph.insert_edge(EdgeInput {
            id: EdgeId(3),
            source: NodeId(1),
            target: NodeId(2),
            relationship_type,
            layer: Layer::Observed,
            revision: 3,
            properties: Vec::new(),
        })?;
        Ok((graph, source, relationship, relationship_type))
    }

    #[test]
    fn nullable_scalar_outputs_decode_nulls_and_empty_strings() -> Result<()> {
        let slot = ResidentNullableRelationSlot(7);
        let integer = ResidentNullableRelationOutputColumn::IntegerProperty {
            slot,
            kind: ResidentNullableRelationBindingKind::Node,
            property: PropertyId(11),
            source_rows: vec![0, 1, 2],
            values: vec![17, 0, -3],
            validity: vec![1, 0, 1],
        };
        assert_eq!(
            decoded_type(&integer, &GraphStore::default())?,
            ColumnType::Integer
        );
        assert_eq!(
            decode(&integer, 0)?,
            ResultValue::Scalar(ScalarValue::Integer(17))
        );
        assert_eq!(decode(&integer, 1)?, ResultValue::Scalar(ScalarValue::Null));
        assert_eq!(
            decode(&integer, 2)?,
            ResultValue::Scalar(ScalarValue::Integer(-3))
        );

        let string = ResidentNullableRelationOutputColumn::StringProperty {
            slot,
            kind: ResidentNullableRelationBindingKind::Node,
            property: PropertyId(12),
            maximum_bytes: 2,
            source_rows: vec![0, 1, crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW],
            offsets: vec![0, 0, 2, 2],
            bytes: b"ok".to_vec(),
            validity: vec![1, 1, 0],
        };
        assert_eq!(
            decoded_type(&string, &GraphStore::default())?,
            ColumnType::String
        );
        assert_eq!(
            decode(&string, 0)?,
            ResultValue::Scalar(ScalarValue::String(Arc::from("")))
        );
        assert_eq!(
            decode(&string, 1)?,
            ResultValue::Scalar(ScalarValue::String(Arc::from("ok")))
        );
        assert_eq!(decode(&string, 2)?, ResultValue::Scalar(ScalarValue::Null));

        let missing = ResidentNullableRelationOutputColumn::NullProperty {
            slot,
            kind: ResidentNullableRelationBindingKind::Node,
            source_rows: vec![0],
        };
        assert_eq!(
            decoded_type(&missing, &GraphStore::default())?,
            ColumnType::Null
        );
        assert_eq!(decode(&missing, 0)?, ResultValue::Scalar(ScalarValue::Null));
        Ok(())
    }

    #[test]
    fn nullable_scalar_decoder_rejects_corrupt_payloads() {
        let invalid_integer = ResidentNullableRelationOutputColumn::IntegerProperty {
            slot: ResidentNullableRelationSlot(0),
            kind: ResidentNullableRelationBindingKind::Relationship,
            property: PropertyId(1),
            source_rows: vec![0],
            values: vec![9],
            validity: vec![0],
        };
        let error = decode(&invalid_integer, 0).expect_err("noncanonical null must fail");
        assert_eq!(error.code, ErrorCode::CorruptStorage);

        let invalid_string = ResidentNullableRelationOutputColumn::StringProperty {
            slot: ResidentNullableRelationSlot(0),
            kind: ResidentNullableRelationBindingKind::Node,
            property: PropertyId(2),
            maximum_bytes: 1,
            source_rows: vec![0],
            offsets: vec![0, 1],
            bytes: vec![0xff],
            validity: vec![1],
        };
        let error = decode(&invalid_string, 0).expect_err("non-UTF-8 output must fail");
        assert_eq!(error.code, ErrorCode::CorruptStorage);
    }

    #[test]
    fn nullable_entity_schema_uses_decoded_values() -> Result<()> {
        let (graph, node, relationship, _) = nullable_fixture_graph()?;
        let null = crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW;
        for (kind, dense, non_null_type) in [
            (
                ResidentNullableRelationBindingKind::Node,
                node,
                ColumnType::Node,
            ),
            (
                ResidentNullableRelationBindingKind::Relationship,
                relationship,
                ColumnType::Relationship,
            ),
        ] {
            let column = |rows| ResidentNullableRelationOutputColumn::Entity {
                slot: ResidentNullableRelationSlot(0),
                kind,
                rows,
            };
            assert_eq!(decoded_type(&column(Vec::new()), &graph)?, ColumnType::Null);
            assert_eq!(decoded_type(&column(vec![null]), &graph)?, ColumnType::Null);
            assert_eq!(
                decoded_type(&column(vec![null, dense]), &graph)?,
                non_null_type.clone()
            );
            assert_eq!(decoded_type(&column(vec![dense]), &graph)?, non_null_type);
        }
        Ok(())
    }

    #[test]
    fn nullable_scalar_schema_uses_decoded_values() -> Result<()> {
        let graph = GraphStore::default();
        let slot = ResidentNullableRelationSlot(2);
        let null = crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW;
        let integer =
            |source_rows, values, validity| ResidentNullableRelationOutputColumn::IntegerProperty {
                slot,
                kind: ResidentNullableRelationBindingKind::Node,
                property: PropertyId(20),
                source_rows,
                values,
                validity,
            };
        assert_eq!(
            decoded_type(&integer(Vec::new(), Vec::new(), Vec::new()), &graph)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(&integer(vec![null], vec![0], vec![0]), &graph)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(&integer(vec![null, 0], vec![0, 7], vec![0, 1]), &graph)?,
            ColumnType::Integer
        );
        assert_eq!(
            decoded_type(&integer(vec![0], vec![7], vec![1]), &graph)?,
            ColumnType::Integer
        );

        let string = |source_rows, offsets, bytes, validity| {
            ResidentNullableRelationOutputColumn::StringProperty {
                slot,
                kind: ResidentNullableRelationBindingKind::Relationship,
                property: PropertyId(21),
                maximum_bytes: 2,
                source_rows,
                offsets,
                bytes,
                validity,
            }
        };
        assert_eq!(
            decoded_type(&string(Vec::new(), vec![0], Vec::new(), Vec::new()), &graph,)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(&string(vec![null], vec![0, 0], Vec::new(), vec![0]), &graph,)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(
                &string(vec![null, 0], vec![0, 0, 2], b"ok".to_vec(), vec![0, 1]),
                &graph,
            )?,
            ColumnType::String
        );
        assert_eq!(
            decoded_type(
                &string(vec![0], vec![0, 2], b"ok".to_vec(), vec![1]),
                &graph,
            )?,
            ColumnType::String
        );
        Ok(())
    }

    #[test]
    fn nullable_relationship_type_schema_uses_decoded_values() -> Result<()> {
        let (graph, _, relationship, relationship_type) = nullable_fixture_graph()?;
        let slot = ResidentNullableRelationSlot(3);
        let null = crate::execution::RESIDENT_NULLABLE_RELATION_NULL_ROW;
        let column = |source_rows, relationship_types| {
            ResidentNullableRelationOutputColumn::RelationshipType {
                slot,
                source_rows,
                relationship_types,
            }
        };
        assert_eq!(
            decoded_type(&column(Vec::new(), Vec::new()), &graph)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(&column(vec![null], vec![RelationshipTypeId(0)]), &graph,)?,
            ColumnType::Null
        );
        assert_eq!(
            decoded_type(
                &column(
                    vec![null, relationship],
                    vec![RelationshipTypeId(0), relationship_type],
                ),
                &graph,
            )?,
            ColumnType::String
        );
        assert_eq!(
            decoded_type(&column(vec![relationship], vec![relationship_type]), &graph,)?,
            ColumnType::String
        );
        Ok(())
    }
}

pub(super) fn plan_is_plain_streamable_read(plan: &PhysicalPlan) -> bool {
    if !plan.read_only || plan.at_time.is_some() || !plan.unions.is_empty() {
        return false;
    }
    let mut scan_patterns = 0usize;
    let mut projections = 0usize;
    for operator in &plan.operators {
        match operator {
            PhysicalOperator::CardinalityCheckpoint { .. }
            | PhysicalOperator::Filter(_)
            | PhysicalOperator::Limit(_) => {}
            PhysicalOperator::ScanPattern {
                optional, pattern, ..
            } => {
                let streamable_pattern = !*optional
                    && pattern.variable.is_none()
                    && pattern.selector == PathSelector::All
                    && pattern.mode == PathMode::DifferentRelationships
                    && pattern.steps.len() == 1
                    && pattern.steps.iter().all(|step| {
                        !step.relationship.variable_length
                            && step.relationship.min_hops.is_none()
                            && step.relationship.max_hops.is_none()
                            && step.relationship.properties.is_empty()
                            && step.relationship.direction != Direction::Undirected
                            && step.node.variable.is_some()
                    });
                if !streamable_pattern {
                    return false;
                }
                scan_patterns += 1;
            }
            PhysicalOperator::Project { projection, .. } => {
                if projection.distinct
                    || projection.items.iter().any(|item| {
                        contains_aggregate(&item.expression)
                            // A `List`/`Map` literal constructs an entity container per row. The
                            // streaming scan/expand executors emit plain per-row values (node,
                            // relationship, property, scalar) and cannot build a container, so a
                            // container projection must reach the variable-path compiler instead —
                            // its OneHopEntityList / OneHopEntityMap outputs seal `RETURN [n,r,m]`
                            // and `RETURN {a: n, b: r, c: m}`. Left here it was mis-routed to the
                            // streaming path, which declined it, and the read fell back to host.
                            || matches!(
                                &item.expression,
                                Expression::List(_) | Expression::Map(_)
                            )
                    })
                {
                    return false;
                }
                projections += 1;
            }
            _ => return false,
        }
    }
    scan_patterns == 1 && projections >= 1
}

/// Counts the projection stages that aggregate.
///
/// The resident segmented compiler emits one program per plan, and the accelerator's segmented
/// graph program can lower only one aggregating stage inside it. A second one — an aggregate over
/// the result of an aggregate, which is how most distribution questions are written — was rejected
/// once the program reached the backend, and that rejection is a hard error rather than a decline,
/// so the query failed instead of falling through to a path that can answer it. Counting the stages
/// here lets the plan decline before a request is built. The CPU resident path lowers a second
/// stage and keeps it.
pub(super) fn aggregating_projection_count(plan: &PhysicalPlan) -> usize {
    plan.operators
        .iter()
        .chain(plan.unions.iter().flat_map(|(_, operators)| operators))
        .filter(|operator| match operator {
            PhysicalOperator::Project { projection, .. } => projection
                .items
                .iter()
                .any(|item| contains_aggregate(&item.expression)),
            _ => false,
        })
        .count()
}

pub(super) fn plan_contains_pattern_comprehension(plan: &PhysicalPlan) -> bool {
    plan.operators
        .iter()
        .chain(plan.unions.iter().flat_map(|(_, operators)| operators))
        .any(|operator| match operator {
            PhysicalOperator::Filter(expression)
            | PhysicalOperator::Unwind { expression, .. }
            | PhysicalOperator::Skip(expression)
            | PhysicalOperator::Limit(expression) => contains_pattern_comprehension(expression),
            PhysicalOperator::Delete { expressions, .. } => {
                expressions.iter().any(contains_pattern_comprehension)
            }
            PhysicalOperator::Project { projection, .. } => projection
                .items
                .iter()
                .any(|item| contains_pattern_comprehension(&item.expression)),
            PhysicalOperator::Sort(items) | PhysicalOperator::TopK { items, .. } => items
                .iter()
                .any(|item| contains_pattern_comprehension(&item.expression)),
            _ => false,
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResidentPatternCountExpressionMode {
    Count,
    Exists,
    NonNullListCount,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResidentPatternCountExpressionShape {
    mode: ResidentPatternCountExpressionMode,
    direction: ResidentDirection,
    relationship_type_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ResidentPatternCountProjection {
    Count {
        output_name: String,
    },
    NonNullListCount {
        output_name: String,
    },
    ExistsWithNode {
        node_output_name: String,
        boolean_output_name: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompiledResidentPatternCountPlan {
    request: ResidentPatternCountRequest,
    outer_variable: String,
    projection: ResidentPatternCountProjection,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompiledResidentPatternPredicatePlan {
    request: ResidentPatternPredicateRequest,
    output_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompiledResidentPatternPairPredicatePlan {
    request: ResidentPatternPairPredicateRequest,
    n_variable: String,
    m_variable: String,
    n_output_name: String,
    m_output_name: String,
}

/// Removes one execution-scoped procedure only when its immutable relation is the relational
/// identity: one row and zero columns. An in-query CALL of that shape preserves every incoming row
/// without adding bindings, filtering, reordering, or multiplying it, so the surrounding native
/// graph plan remains complete after the operator is erased.
pub(super) fn erase_in_query_unit_procedure(
    plan: &PhysicalPlan,
    procedures: &ProcedureCatalog,
    parameters: &BTreeMap<String, ResultValue>,
) -> Result<Option<PhysicalPlan>> {
    if !plan.unions.is_empty() {
        return Ok(None);
    }

    let mut call_index = None;
    for (index, operator) in plan.operators.iter().enumerate() {
        if !matches!(operator, PhysicalOperator::BuiltinProcedure(_)) {
            continue;
        }
        if call_index.replace(index).is_some() {
            return Ok(None);
        }
    }
    let Some(call_index) = call_index else {
        return Ok(None);
    };
    let PhysicalOperator::BuiltinProcedure(call) = &plan.operators[call_index] else {
        return Err(Error::internal(
            "unit procedure erasure selected a non-procedure operator",
        ));
    };

    // Keep the accepted surface deliberately exact. Validation below proves the registered
    // relation, while these shape checks ensure erasure never hides argument or YIELD semantics.
    if call.standalone
        || call.argument_mode != CallArgumentMode::Explicit
        || !call.arguments.is_empty()
        || call.yield_mode != CallYieldMode::Omitted
        || !call.yields.is_empty()
    {
        return Ok(None);
    }
    let ResolvedProcedure::ExecutionScoped(procedure) =
        validate_call(call, Some(procedures), Some(parameters))?
    else {
        return Ok(None);
    };
    if !procedure.inputs().is_empty()
        || !procedure.outputs().is_empty()
        || procedure.row_count() != 1
    {
        return Ok(None);
    }

    let mut erased = plan.clone();
    erased.operators.remove(call_index);
    Ok(Some(erased))
}

pub(super) fn variable_path_publication_one_hop_entities(
    publication: &crate::execution::ResidentVariablePathPublicationRow,
) -> Result<(u32, u32, u32)> {
    let Some(path) = publication.path.as_ref() else {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated mandatory one-hop publication was null-extended",
        ));
    };
    let ([start, end], [relationship]) = (path.nodes.as_slice(), path.relationships.as_slice())
    else {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated fixed one-hop publication has a malformed entity trail",
        ));
    };
    if publication.start != *start {
        return Err(Error::new(
            ErrorCode::CorruptStorage,
            "validated fixed one-hop publication start disagrees with its trail",
        ));
    }
    Ok((*start, *relationship, *end))
}

pub(super) fn record_variable_path_publication_dependencies(
    publication: &crate::execution::ResidentVariablePathPublicationRow,
    context: &ExecutionContext<'_>,
    dependencies: &mut TransactionDependencies,
) -> Result<()> {
    let path = publication.path.as_ref();
    let retained_nodes = std::iter::once(publication.start)
        .chain(publication.bound_terminal)
        .chain(path.into_iter().flat_map(|path| path.nodes.iter().copied()));
    for dense in retained_nodes {
        let selected = context.graph.node_dense(dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "validated variable path selected a deleted node",
            )
        })?;
        dependencies
            .entities
            .insert(EntityDependency::Node(selected.id()), selected.revision());
    }
    for dense in path
        .into_iter()
        .flat_map(|path| path.relationships.iter().copied())
    {
        let selected = context.graph.edge_dense(dense).ok_or_else(|| {
            Error::new(
                ErrorCode::CorruptStorage,
                "validated variable path selected a deleted relationship",
            )
        })?;
        dependencies.entities.insert(
            EntityDependency::Relationship(selected.id()),
            selected.revision(),
        );
    }
    Ok(())
}

pub(super) fn decode_segmented_aggregation_cell(
    relation: &ResidentSegmentedRelation,
    index: usize,
    graph: &GraphReadView<'_>,
) -> Result<ResultValue> {
    let cell = relation.cells.get(index).copied().ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "segmented aggregation result cell is missing",
        )
    })?;
    let value = match cell.tag {
        ResidentSegmentedValueTag::Null => ResultValue::Scalar(ScalarValue::Null),
        ResidentSegmentedValueTag::Boolean => {
            ResultValue::Scalar(ScalarValue::Boolean(cell.payload != 0))
        }
        ResidentSegmentedValueTag::Integer => {
            ResultValue::Scalar(ScalarValue::Integer(cell.payload as i64))
        }
        ResidentSegmentedValueTag::Float => ResultValue::Scalar(ScalarValue::Float(OrderedFloat(
            f64::from_bits(cell.payload),
        ))),
        ResidentSegmentedValueTag::String => {
            let bytes = segmented_aggregation_bytes(relation, cell.payload, cell.auxiliary)?;
            let value = std::str::from_utf8(bytes).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "validated segmented aggregation returned invalid UTF-8",
                )
            })?;
            ResultValue::Scalar(ScalarValue::String(Arc::from(value)))
        }
        ResidentSegmentedValueTag::Bytes => {
            let bytes = segmented_aggregation_bytes(relation, cell.payload, cell.auxiliary)?;
            ResultValue::Scalar(ScalarValue::Bytes(Arc::from(bytes)))
        }
        ResidentSegmentedValueTag::Map => {
            let bytes = segmented_aggregation_bytes(relation, cell.payload, cell.auxiliary)?;
            crate::document::validate_canonical(bytes, crate::document::DocumentRoot::Map)?;
            ResultValue::from_property(ScalarValue::Map(DocumentMap::from_canonical(Arc::from(
                bytes,
            ))))?
        }
        ResidentSegmentedValueTag::List => {
            let start = usize::try_from(cell.payload).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented aggregation list offset exceeds usize",
                )
            })?;
            let length = usize::try_from(cell.auxiliary).map_err(|_| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented aggregation list length exceeds usize",
                )
            })?;
            let end = start.checked_add(length).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented aggregation list range overflow",
                )
            })?;
            if start < relation.top_level_cell_count() || end > relation.cells.len() {
                return Err(Error::new(
                    ErrorCode::CorruptStorage,
                    "segmented aggregation list range is outside the validated suffix",
                ));
            }
            ResultValue::List(
                (start..end)
                    .map(|child| decode_segmented_aggregation_cell(relation, child, graph))
                    .collect::<Result<Vec<_>>>()?,
            )
        }
        ResidentSegmentedValueTag::Node => {
            let id = NodeId(cell.payload);
            let dense = graph.node(id).map(|node| node.dense()).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "sealed segmented aggregation returned an absent node identity",
                )
            })?;
            ResultValue::Node(materialize_node(graph, dense)?)
        }
        ResidentSegmentedValueTag::Relationship => {
            let id = EdgeId(cell.payload);
            let dense = graph.edge(id).map(|edge| edge.dense()).ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "sealed segmented aggregation returned an absent relationship identity",
                )
            })?;
            ResultValue::Relationship(materialize_edge(graph, dense)?)
        }
    };
    Ok(value)
}

pub(super) fn segmented_aggregation_bytes(
    relation: &ResidentSegmentedRelation,
    offset: u64,
    length: u64,
) -> Result<&[u8]> {
    let start = usize::try_from(offset).map_err(|_| {
        Error::new(
            ErrorCode::CorruptStorage,
            "segmented aggregation byte offset exceeds usize",
        )
    })?;
    let length = usize::try_from(length).map_err(|_| {
        Error::new(
            ErrorCode::CorruptStorage,
            "segmented aggregation byte length exceeds usize",
        )
    })?;
    let end = start.checked_add(length).ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "segmented aggregation byte range overflow",
        )
    })?;
    relation.arena.get(start..end).ok_or_else(|| {
        Error::new(
            ErrorCode::CorruptStorage,
            "segmented aggregation byte range is outside the validated arena",
        )
    })
}

pub(super) fn result_values_type(values: &[ResultValue]) -> ColumnType {
    let mut value_type = ColumnType::Null;
    for value in values {
        let next = value.column_type();
        if next == ColumnType::Null {
            continue;
        }
        if value_type == ColumnType::Null {
            value_type = next;
        } else if value_type != next {
            return ColumnType::Any;
        }
    }
    value_type
}

pub(super) fn materialized_order_column(
    rows: &[Row],
    expression: &Expression,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
    host_scratch: &mut ScratchReservation,
) -> Result<ResidentOrderColumn> {
    let offset_count = rows.len().checked_add(1).ok_or_else(|| {
        Error::new(
            ErrorCode::ResultBudgetExceeded,
            "materialized sort-key offset count overflow",
        )
    })?;
    let requested_fixed_bytes = offset_count
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|bytes| bytes.checked_add(rows.len()))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "materialized sort-key fixed storage overflow",
            )
        })?;
    let prior_bytes = host_scratch.bytes();
    host_scratch.resize(
        prior_bytes
            .checked_add(requested_fixed_bytes)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::ResultBudgetExceeded,
                    "materialized sort-key reservation size overflow",
                )
            })?,
    )?;
    let allocation_error = || {
        Error::new(
            ErrorCode::ResultBudgetExceeded,
            "materialized sort-key storage cannot be admitted within the query memory budget",
        )
    };
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(offset_count)
        .map_err(|_| allocation_error())?;
    let mut digits = Vec::new();
    let mut validity = Vec::new();
    validity
        .try_reserve_exact(rows.len())
        .map_err(|_| allocation_error())?;
    let fixed_bytes = offsets
        .capacity()
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|bytes| bytes.checked_add(validity.capacity()))
        .ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "materialized sort-key retained capacity overflow",
            )
        })?;
    host_scratch.resize(prior_bytes.checked_add(fixed_bytes).ok_or_else(|| {
        Error::new(
            ErrorCode::ResultBudgetExceeded,
            "materialized sort-key retained reservation overflow",
        )
    })?)?;
    offsets.push(0);
    for (position, row) in rows.iter().enumerate() {
        if position & 4095 == 0 {
            check_execution(context)?;
        }
        let value = evaluate_state(expression, row, state, context)?;
        let encoded_length = total_order_key_len(&value)?;
        let next_digit_bytes = digits.len().checked_add(encoded_length).ok_or_else(|| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "materialized sort-key payload size overflow",
            )
        })?;
        if next_digit_bytes > u32::MAX as usize {
            return Err(Error::new(
                ErrorCode::ResultBudgetExceeded,
                "materialized sort-key payload exceeds u32",
            ));
        }
        if next_digit_bytes > digits.capacity() {
            host_scratch.resize(
                prior_bytes
                    .checked_add(fixed_bytes)
                    .and_then(|bytes| bytes.checked_add(next_digit_bytes))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "materialized sort-key retained reservation overflow",
                        )
                    })?,
            )?;
            digits
                .try_reserve_exact(next_digit_bytes - digits.len())
                .map_err(|_| allocation_error())?;
            host_scratch.resize(
                prior_bytes
                    .checked_add(fixed_bytes)
                    .and_then(|bytes| bytes.checked_add(digits.capacity()))
                    .ok_or_else(|| {
                        Error::new(
                            ErrorCode::ResultBudgetExceeded,
                            "materialized sort-key retained capacity overflow",
                        )
                    })?,
            )?;
        }
        let appended = append_total_order_key(&mut digits, &value)?;
        debug_assert_eq!(appended, encoded_length);
        offsets.push(u32::try_from(digits.len()).map_err(|_| {
            Error::new(
                ErrorCode::ResultBudgetExceeded,
                "materialized sort-key payload exceeds u32",
            )
        })?);
        validity.push(u8::from(!matches!(
            &value,
            ResultValue::Scalar(ScalarValue::Null)
        )));
    }
    Ok(ResidentOrderColumn {
        offsets,
        digits,
        validity,
    })
}

pub(super) fn reorder_rows(rows: Vec<Row>, positions: &[u32]) -> Result<Vec<Row>> {
    let mut source = rows.into_iter().map(Some).collect::<Vec<_>>();
    let mut output = Vec::with_capacity(positions.len());
    for position in positions {
        let position = *position as usize;
        let row = source
            .get_mut(position)
            .and_then(Option::take)
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::CorruptStorage,
                    "resident sort returned a duplicate or out-of-range position",
                )
            })?;
        output.push(row);
    }
    Ok(output)
}

pub(super) fn procedure_dense_argument(
    expression: &Expression,
    input: &Row,
    state: &ExecutionState<'_>,
    context: &ExecutionContext<'_>,
) -> Result<u32> {
    let value = evaluate_state(expression, input, state, context)?;
    let id = match value {
        ResultValue::Node(node) => node.id,
        ResultValue::Scalar(ScalarValue::Integer(value)) if value >= 0 => {
            NodeId(value.cast_unsigned())
        }
        _ => {
            return Err(Error::new(
                ErrorCode::QueryType,
                "graph procedure node argument must be a node or non-negative stable node ID",
            ));
        }
    };
    state
        .graph
        .node(id)
        .filter(|node| state.read_layers.contains_layer(node.layer()))
        .map(crate::view::NodeReadView::dense)
        .ok_or_else(|| Error::new(ErrorCode::QueryType, "graph procedure node is not visible"))
}

pub(super) type ProcedureFields = Vec<(&'static str, BindingValue)>;

/// Evaluate an explicit deterministic temporal constructor for native-plan constant folding.
/// The zero-argument clock form is intentionally excluded: it must remain bound to the query's
/// resolved timestamp instead of being folded with a synthetic host time.
pub(crate) fn evaluate_explicit_temporal_constructor(
    name: &str,
    values: &[ResultValue],
) -> Result<ResultValue> {
    if values.is_empty() {
        return Err(Error::internal(
            "explicit temporal constant folding received a clock constructor",
        ));
    }
    if values
        .iter()
        .any(|value| matches!(value, ResultValue::Scalar(ScalarValue::Null)))
    {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    temporal_constructor(name, values, 0)
}

/// Evaluate one deterministic duration constructor through the same normalization and range
/// checks used by ordinary Cypher execution.
pub(crate) fn evaluate_explicit_duration_constructor(
    values: &[ResultValue],
) -> Result<ResultValue> {
    require_arity("duration", values, 1)?;
    if values
        .iter()
        .any(|value| matches!(value, ResultValue::Scalar(ScalarValue::Null)))
    {
        return Ok(ResultValue::Scalar(ScalarValue::Null));
    }
    duration_constructor(&values[0])
}
