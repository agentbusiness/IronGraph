//! Regression coverage for query results that previously diverged from Cypher semantics on the
//! production host path (`backend: None`).

// Test-only target. The crate denies `expect`, `unwrap`, and `panic`; in a test a failed
// expectation is how the test reports.
#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::{collections::BTreeMap, time::Instant};

use irongraph::{
    Bookmark, EdgeId, Layer, NodeId, ProjectId, Result, ScalarValue,
    cypher::{BindCapabilities, ExecutionContext, ExecutionOutput, QueryEngine, ResultValue},
    graph::{
        EdgeInput, GraphStore, NodeInput, TemporalDeclaration, TemporalSample, TemporalStore,
        TemporalType,
    },
    types::EntityKind,
};
use tokio_util::sync::CancellationToken;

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
        bookmark: Bookmark { term: 1, index: 1 },
        mutation_revision: graph.revision().saturating_add(1),
        resolved_time_nanos: 0,
        transaction_time_nanos: None,
        next_node_id: 1_000,
        next_edge_id: 1_000,
        predicate_versions: BTreeMap::new(),
        capabilities: BindCapabilities {
            write: true,
            ..BindCapabilities::default()
        },
        max_result_rows: 1_000_000,
        max_batch_rows: 65_536,
        optimizer_statistics: None,
        backend: None,
        cancellation: CancellationToken::new(),
        deadline: Some(Instant::now() + std::time::Duration::from_secs(30)),
        resolved_query_at_time_nanos: None,
    }
}

/// Builds `:Node` vertices `1..=nodes` carrying `id`, plus `:R` edges.
fn graph(nodes: u64, edges: &[(u64, u64)]) -> GraphStore {
    let graph = GraphStore::default();
    let label = graph.catalog_mut().intern_label("Node").unwrap();
    let id = graph.catalog_mut().intern_property("id").unwrap();
    let rel = graph.catalog_mut().intern_relationship_type("R").unwrap();
    for node in 1..=nodes {
        graph
            .insert_node(NodeInput {
                id: NodeId(node),
                layer: Layer::Observed,
                revision: 1,
                labels: vec![label],
                properties: vec![(id, ScalarValue::Integer(node as i64))],
            })
            .unwrap();
    }
    for (index, (source, target)) in edges.iter().enumerate() {
        graph
            .insert_edge(EdgeInput {
                id: EdgeId(index as u64 + 1),
                source: NodeId(*source),
                target: NodeId(*target),
                relationship_type: rel,
                layer: Layer::Observed,
                revision: 1,
                properties: Vec::new(),
            })
            .unwrap();
    }
    graph
}

fn run(graph: &GraphStore, query: &str) -> Result<ExecutionOutput> {
    QueryEngine.execute(query, &mut context(graph))
}

/// Result rows as `column name -> value` maps.
fn rows(output: &ExecutionOutput) -> Vec<BTreeMap<String, ResultValue>> {
    let mut rows = Vec::new();
    for batch in &output.result.batches {
        for row in 0..batch.row_count {
            rows.push(
                batch
                    .columns
                    .iter()
                    .map(|column| (column.name.clone(), column.values[row].clone()))
                    .collect(),
            );
        }
    }
    rows
}

fn single(graph: &GraphStore, query: &str) -> ResultValue {
    let output = run(graph, query).unwrap_or_else(|error| panic!("{query}: {error:?}"));
    let rows = rows(&output);
    assert_eq!(rows.len(), 1, "{query} must return one row: {rows:?}");
    assert_eq!(rows[0].len(), 1, "{query} must return one column: {rows:?}");
    rows[0].values().next().unwrap().clone()
}

fn int(value: i64) -> ResultValue {
    ResultValue::Scalar(ScalarValue::Integer(value))
}

fn boolean(value: bool) -> ResultValue {
    ResultValue::Scalar(ScalarValue::Boolean(value))
}

// --- Dead LET bindings must only be pruned when nothing later reads them. ---

#[test]
fn let_binding_used_only_by_create_keeps_its_value() {
    let graph = graph(0, &[]);
    assert_eq!(
        single(&graph, "LET x = 5 CREATE (n:Made {v: x}) RETURN n.v AS v"),
        int(5)
    );
}

#[test]
fn let_binding_used_only_by_set_keeps_its_value() {
    let graph = graph(1, &[]);
    assert_eq!(
        single(
            &graph,
            "MATCH (n:Node) LET v = 7 SET n.p = v RETURN n.p AS p"
        ),
        int(7)
    );
}

#[test]
fn let_binding_survives_return_star() {
    let graph = graph(0, &[]);
    let output = run(&graph, "LET x = 1 RETURN *").unwrap();
    let rows = rows(&output);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("x"), Some(&int(1)));
}

#[test]
fn let_bound_node_reused_by_a_later_match_stays_bound() {
    // 1 -> 2, 3 -> 4: only node 1 starts a path, so the re-used binding yields one row.
    let graph = graph(4, &[(1, 2), (3, 4)]);
    assert_eq!(
        single(
            &graph,
            "MATCH (n:Node {id: 1}) LET a = n MATCH (a)-[:R]->(b) RETURN count(b) AS c"
        ),
        int(1)
    );
}

// --- Reachability fast paths must respect a repeated start variable. ---

#[test]
fn counting_nodes_on_cycles_does_not_count_merely_reachable_nodes() {
    // 1 -> 2 -> 3 -> 1 is a cycle; 4 is reachable from it but lies on no cycle.
    let graph = graph(4, &[(1, 2), (2, 3), (3, 1), (3, 4)]);
    assert_eq!(
        single(&graph, "MATCH (n)-[*]->(n) RETURN count(DISTINCT n) AS c"),
        int(3)
    );
    assert_eq!(
        single(
            &graph,
            "MATCH (n:Node)-[:R*]->(n:Node) RETURN count(DISTINCT n) AS c"
        ),
        int(3)
    );
    // The distinct-endpoint form with different variables still counts every reachable node.
    assert_eq!(
        single(&graph, "MATCH (n)-[*]->(m) RETURN count(DISTINCT m) AS c"),
        int(4)
    );
}

// --- Deep traversals must not overflow the thread stack. ---

#[test]
fn deep_variable_length_traversal_does_not_overflow_the_stack() {
    // One recursion frame per hop; a small explicit stack makes the test independent of frame
    // sizes and build profile.
    let nodes = 3_000_u64;
    let edges = (1..nodes).map(|node| (node, node + 1)).collect::<Vec<_>>();
    let graph = graph(nodes, &edges);
    let result = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            single(
                &graph,
                "MATCH (a:Node {id: 1})-[:R*]->(b) RETURN max(b.id) AS m",
            )
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(result, int(nodes as i64));
}

fn null() -> ResultValue {
    ResultValue::Scalar(ScalarValue::Null)
}

fn float(value: f64) -> ResultValue {
    ResultValue::Scalar(ScalarValue::Float(value.into()))
}

fn list(values: Vec<ResultValue>) -> ResultValue {
    ResultValue::List(values)
}

// --- Cypher expression semantics. ---

#[test]
fn regex_match_requires_the_whole_string() {
    let graph = graph(0, &[]);
    for (query, expected) in [
        ("RETURN 'abc' =~ 'b' AS r", false),
        ("RETURN 'abc' =~ 'a.*' AS r", true),
        ("RETURN 'abc' =~ 'ab' AS r", false),
        // A full match exists even though the leftmost alternative is shorter.
        ("RETURN 'ab' =~ 'a|ab' AS r", true),
        // Inline multi-line mode must not turn the anchors into line anchors.
        ("RETURN 'a\nb' =~ '(?m)a' AS r", false),
        ("RETURN 'ABC' =~ '(?i)abc' AS r", true),
    ] {
        assert_eq!(single(&graph, query), boolean(expected), "{query}");
    }
    assert_eq!(single(&graph, "RETURN null =~ 'a' AS r"), null());
    let error = run(&graph, "RETURN 'a' =~ '(' AS r").unwrap_err();
    assert!(
        error.message.contains("invalid regular expression"),
        "{error:?}"
    );
}

#[test]
fn negative_list_indexes_count_from_the_end() {
    let graph = graph(0, &[]);
    for (query, expected) in [
        ("RETURN [1, 2, 3][-1] AS v", int(3)),
        ("RETURN [1, 2, 3][-3] AS v", int(1)),
        ("RETURN [1, 2, 3][-4] AS v", null()),
        ("RETURN [1, 2, 3][0] AS v", int(1)),
        ("RETURN [1, 2, 3][3] AS v", null()),
        ("WITH [10, 20] AS xs RETURN xs[-1] AS v", int(20)),
    ] {
        assert_eq!(single(&graph, query), expected, "{query}");
    }
}

#[test]
fn and_or_short_circuit_and_keep_three_valued_logic() {
    let graph = graph(3, &[]);
    for (query, expected) in [
        // The guarded division is never evaluated.
        (
            "WITH 0 AS x RETURN x <> 0 AND 10 / x > 1 AS r",
            boolean(false),
        ),
        ("WITH 0 AS x RETURN x = 0 OR 10 / x > 1 AS r", boolean(true)),
        ("RETURN null AND false AS r", boolean(false)),
        ("RETURN null AND true AS r", null()),
        ("RETURN null OR true AS r", boolean(true)),
        ("RETURN null OR false AS r", null()),
        ("RETURN true AND null AS r", null()),
    ] {
        assert_eq!(single(&graph, query), expected, "{query}");
    }
    assert_eq!(
        single(
            &graph,
            "MATCH (n:Node) WHERE n.id <> 1 AND 10 / (n.id - 1) > 0 RETURN count(n) AS c"
        ),
        int(2)
    );
}

#[test]
fn ordering_before_collect_survives_aggregation() {
    let graph = graph(0, &[]);
    assert_eq!(
        single(
            &graph,
            "UNWIND [3, 1, 2] AS x WITH x ORDER BY x RETURN collect(x)[0] AS first"
        ),
        int(1)
    );
    let output = run(
        &graph,
        "UNWIND [3, 1, 2] AS x WITH x ORDER BY x \
         RETURN count(*) AS c, collect(x)[..2] AS low, \
         CASE WHEN true THEN collect(x) END AS all",
    )
    .unwrap();
    let rows = rows(&output);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["c"], int(3));
    assert_eq!(rows[0]["low"], list(vec![int(1), int(2)]));
    assert_eq!(rows[0]["all"], list(vec![int(1), int(2), int(3)]));
}

#[test]
fn filter_after_optional_match_removes_null_extended_rows() {
    // 1 -> 2; nodes 2 and 3 have no outgoing relationship.
    let graph = graph(3, &[(1, 2)]);
    let ids = |query: &str| {
        rows(&run(&graph, query).unwrap())
            .into_iter()
            .map(|row| row["id"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(
            "MATCH (a:Node) OPTIONAL MATCH (a)-[:R]->(b) FILTER b IS NOT NULL \
             RETURN a.id AS id ORDER BY id"
        ),
        vec![int(1)]
    );
    // WHERE attached to OPTIONAL MATCH still decides the match and keeps every outer row.
    assert_eq!(
        ids(
            "MATCH (a:Node) OPTIONAL MATCH (a)-[:R]->(b) WHERE b.id = 99 \
             RETURN a.id AS id ORDER BY id"
        ),
        vec![int(1), int(2), int(3)]
    );
}

#[test]
fn backtick_quoted_names_are_never_keywords() {
    let graph = graph(0, &[]);
    // Prime the plan cache with the keyword form first.
    assert_eq!(single(&graph, "RETURN true AS v"), boolean(true));
    assert_eq!(
        single(&graph, "WITH 5 AS `true` RETURN `true` AS v"),
        int(5)
    );
    assert_eq!(
        single(&graph, "WITH 6 AS `null` RETURN `null` AS v"),
        int(6)
    );
    assert_eq!(
        single(&graph, "WITH 7 AS `case` RETURN `case` AS v"),
        int(7)
    );
    assert_eq!(single(&graph, "RETURN true AS v"), boolean(true));
}

#[test]
fn round_moves_exact_halves_toward_positive_infinity() {
    let graph = graph(0, &[]);
    for (query, expected) in [
        ("RETURN round(-1.5) AS v", -1.0),
        ("RETURN round(-2.5) AS v", -2.0),
        ("RETURN round(2.5) AS v", 3.0),
        ("RETURN round(-1.6) AS v", -2.0),
        ("RETURN round(0.49999999999999994) AS v", 0.0),
    ] {
        assert_eq!(single(&graph, query), float(expected), "{query}");
    }
}

#[test]
fn count_fast_paths_report_their_predicate_dependencies() {
    let graph = graph(3, &[(1, 2)]);
    for query in [
        "MATCH (n:Node) RETURN count(n) AS c",
        "MATCH ()-[r:R]->() RETURN count(r) AS c",
        "MATCH (n:Node) RETURN count(DISTINCT n.id) AS c",
        "MATCH (n:Node)-[:R*]->(m) RETURN count(DISTINCT m) AS c",
    ] {
        let output = run(&graph, query).unwrap();
        assert!(
            !output.dependencies.predicates.is_empty(),
            "{query} must report the label or type population it read"
        );
    }
}

// --- Fast paths must read a declared temporal property's current sample. ---

fn temporal_quantities() -> (GraphStore, TemporalStore) {
    let graph = GraphStore::default();
    let item = graph.catalog_mut().intern_label("Item").unwrap();
    let qty = graph.catalog_mut().intern_property("qty").unwrap();
    for id in 1_u64..=3 {
        graph
            .insert_node(NodeInput {
                id: NodeId(id),
                layer: Layer::Observed,
                revision: id,
                labels: vec![item],
                // The canonical column keeps this value once the property is declared temporal.
                properties: vec![(qty, ScalarValue::Integer(0))],
            })
            .unwrap();
    }
    let temporal = TemporalStore::default();
    temporal
        .declare(
            TemporalDeclaration {
                entity_kind: EntityKind::Node,
                target: item.0,
                property: qty,
                value_type: TemporalType::Integer,
                retention_nanos: 1_000_000,
            },
            1_000,
        )
        .unwrap();
    let mut sequence_index = 0;
    for entity_id in 1_u64..=3 {
        for (time, value) in [(2_000_i64, 1_i64), (3_000, 2), (4_000, 3)] {
            sequence_index += 1;
            temporal
                .append(
                    EntityKind::Node,
                    item.0,
                    TemporalSample {
                        entity_id,
                        property: qty,
                        event_time_nanos: time,
                        sequence_index,
                        value: ScalarValue::Integer(value * 10 * entity_id as i64),
                    },
                    5_000,
                )
                .unwrap();
        }
    }
    (graph, temporal)
}

#[test]
fn integer_fast_paths_read_declared_temporal_properties_from_the_series() {
    let (graph, temporal) = temporal_quantities();
    let run_temporal = |query: &str| {
        let mut context = context(&graph);
        context.temporal = Some(&temporal);
        context.bookmark = Bookmark {
            term: 1,
            index: 1_000,
        };
        context.resolved_time_nanos = 5_000;
        context.capabilities = BindCapabilities::default();
        rows(&QueryEngine.execute(query, &mut context).unwrap())
    };
    // Current samples are 30, 60 and 90; the canonical column still holds 0 for every node.
    assert_eq!(
        run_temporal("MATCH (n:Item) RETURN sum(n.qty) AS s")[0]["s"],
        int(180)
    );
    assert_eq!(
        run_temporal("MATCH (n:Item) RETURN max(n.qty) AS m")[0]["m"],
        int(90)
    );
    assert_eq!(
        run_temporal("MATCH (n:Item) RETURN count(DISTINCT n.qty) AS c")[0]["c"],
        int(3)
    );
    assert_eq!(
        run_temporal("MATCH (n:Item) RETURN n.qty AS q ORDER BY q LIMIT 2")
            .into_iter()
            .map(|row| row["q"].clone())
            .collect::<Vec<_>>(),
        vec![int(30), int(60)]
    );
}

#[test]
fn expired_temporal_samples_are_not_served_by_an_idle_column() {
    // Retention is 1 ms; the newest samples were written at 4 µs. Nothing has written the column
    // since, so it still physically holds every sample.
    let (graph, temporal) = temporal_quantities();
    let read_at = |now: i64| {
        let mut context = context(&graph);
        context.temporal = Some(&temporal);
        context.bookmark = Bookmark {
            term: 1,
            index: 1_000,
        };
        context.resolved_time_nanos = now;
        context.capabilities = BindCapabilities::default();
        rows(
            &QueryEngine
                .execute(
                    "MATCH (n:Item) RETURN n.qty AS q ORDER BY id(n)",
                    &mut context,
                )
                .unwrap(),
        )
        .into_iter()
        .map(|row| row["q"].clone())
        .collect::<Vec<_>>()
    };
    assert_eq!(read_at(5_000), vec![int(30), int(60), int(90)]);
    assert_eq!(read_at(10_000_000), vec![null(), null(), null()]);
}

// --- The MCP document write must produce the record the console lists. ---

#[test]
fn mcp_document_write_produces_the_console_document_shape() {
    let mcp_save = "MERGE (document:Document {document_id: $document_id}) \
                    ON CREATE SET document.created_at = $now \
                    SET document.title = coalesce($title, document.title), document.body = $body, \
                    document.source = coalesce($source, document.source), document.updated_at = $now \
                    RETURN document.document_id AS document_id, document.title AS title, \
                    document.created_at AS created_at, document.updated_at AS updated_at";
    let text = |value: &str| ResultValue::Scalar(ScalarValue::String(value.into()));
    let empty = graph(0, &[]);
    let mut creating = context(&empty);
    creating.parameters = BTreeMap::from([
        ("document_id".to_owned(), text("doc-1")),
        ("title".to_owned(), text("Decision")),
        ("body".to_owned(), text("Keep this")),
        ("source".to_owned(), ResultValue::Scalar(ScalarValue::Null)),
        ("now".to_owned(), text("2026-12-05T10:00:00.000Z")),
    ]);
    let output = QueryEngine.execute(mcp_save, &mut creating).unwrap();
    let created = rows(&output);
    assert_eq!(created.len(), 1);
    assert_eq!(created[0]["document_id"], text("doc-1"));
    assert_eq!(created[0]["title"], text("Decision"));
    assert_eq!(created[0]["created_at"], text("2026-12-05T10:00:00.000Z"));
    assert_eq!(created[0]["updated_at"], text("2026-12-05T10:00:00.000Z"));

    // An update that omits the title keeps the stored one.
    let existing = graph(0, &[]);
    let label = existing.catalog_mut().intern_label("Document").unwrap();
    let properties = ["document_id", "title", "created_at"]
        .map(|name| existing.catalog_mut().intern_property(name).unwrap());
    existing
        .insert_node(NodeInput {
            id: NodeId(1),
            layer: Layer::Observed,
            revision: 1,
            labels: vec![label],
            properties: vec![
                (properties[0], ScalarValue::String("doc-1".into())),
                (properties[1], ScalarValue::String("Kept".into())),
                (
                    properties[2],
                    ScalarValue::String("2026-01-01T00:00:00.000Z".into()),
                ),
            ],
        })
        .unwrap();
    let mut updating = context(&existing);
    updating.parameters = BTreeMap::from([
        ("document_id".to_owned(), text("doc-1")),
        ("title".to_owned(), ResultValue::Scalar(ScalarValue::Null)),
        ("body".to_owned(), text("Updated")),
        ("source".to_owned(), ResultValue::Scalar(ScalarValue::Null)),
        ("now".to_owned(), text("2026-12-05T11:00:00.000Z")),
    ]);
    let updated = rows(&QueryEngine.execute(mcp_save, &mut updating).unwrap());
    assert_eq!(updated[0]["title"], text("Kept"));
    assert_eq!(updated[0]["created_at"], text("2026-01-01T00:00:00.000Z"));
    assert_eq!(updated[0]["updated_at"], text("2026-12-05T11:00:00.000Z"));
}

// --- Per-row executor costs must not change results. ---

#[test]
fn unwinding_a_collected_list_is_linear_and_keeps_live_bindings() {
    let graph = graph(0, &[]);
    // Copying the 30,000-element list into each of 30,000 rows would take minutes.
    let started = Instant::now();
    assert_eq!(
        single(
            &graph,
            "UNWIND range(1, 30000) AS i WITH collect(i) AS xs UNWIND xs AS x RETURN sum(x) AS s"
        ),
        int(450_015_000)
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(20));
    // When the list is read later it must stay bound.
    let output = run(&graph, "WITH [1, 2] AS xs UNWIND xs AS x RETURN xs, x").unwrap();
    let rows = rows(&output);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1]["xs"], list(vec![int(1), int(2)]));
    assert_eq!(rows[1]["x"], int(2));
    let output = run(&graph, "WITH [1, 2] AS xs UNWIND xs AS x RETURN *").unwrap();
    assert_eq!(rows_of(&output, "xs"), vec![list(vec![int(1), int(2)]); 2]);
    let output = run(
        &graph,
        "WITH [3, 4] AS xs UNWIND xs AS x WITH x WHERE x > 3 RETURN x",
    )
    .unwrap();
    assert_eq!(rows_of(&output, "x"), vec![int(4)]);
}

fn rows_of(output: &ExecutionOutput, column: &str) -> Vec<ResultValue> {
    rows(output)
        .into_iter()
        .map(|row| row[column].clone())
        .collect()
}

#[test]
fn entity_identity_keys_keep_distinct_and_grouping_results() {
    // 1 -> 2, 1 -> 3, 2 -> 3, 3 -> 3
    let graph = graph(3, &[(1, 2), (1, 3), (2, 3), (3, 3)]);
    assert_eq!(
        single(
            &graph,
            "MATCH (a)-[:R]->(b) WITH DISTINCT b RETURN count(*) AS c"
        ),
        int(2)
    );
    let output = run(
        &graph,
        "MATCH (a)-[:R]->(b) RETURN b.id AS b, count(a) AS c ORDER BY b",
    )
    .unwrap();
    assert_eq!(rows_of(&output, "c"), vec![int(1), int(3)]);
    assert_eq!(
        single(
            &graph,
            "MATCH p = (a)-[:R]->(b) WITH DISTINCT p RETURN count(*) AS c"
        ),
        int(4)
    );
    assert_eq!(
        single(
            &graph,
            "MATCH (a)-[:R]->(b) WITH a, collect(b) AS bs RETURN count(DISTINCT bs) AS c"
        ),
        // Node 1 collects [2, 3]; nodes 2 and 3 both collect [3].
        int(2)
    );
    let output = run(
        &graph,
        "MATCH (n:Node) RETURN id(n) AS i, n.id AS p ORDER BY i",
    )
    .unwrap();
    assert_eq!(rows_of(&output, "i"), rows_of(&output, "p"));
    assert_eq!(
        single(
            &graph,
            "MATCH p = (a:Node {id: 1})-[:R*2]->(b) RETURN max(length(p)) AS l"
        ),
        int(2)
    );
}
