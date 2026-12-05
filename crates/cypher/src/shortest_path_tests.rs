//! Breadth-first shortest paths must return exactly what enumeration followed by selection returns.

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
        bookmark: Bookmark {
            term: 1,
            index: graph.revision(),
        },
        mutation_revision: graph.revision() + 1,
        resolved_time_nanos: 0,
        transaction_time_nanos: None,
        next_node_id: 1_000,
        next_edge_id: 1_000,
        predicate_versions: BTreeMap::new(),
        capabilities: BindCapabilities::default(),
        max_result_rows: 50_000_000,
        max_batch_rows: 1_000_000,
        optimizer_statistics: None,
        backend: None,
        cancellation: CancellationToken::new(),
        deadline: None,
        resolved_query_at_time_nanos: None,
    }
}

/// Deterministic pseudo-random graph with cycles, parallel relationships, and self-loops.
fn random_graph(seed: u64, nodes: u64, edges: u64) -> Result<GraphStore> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = |bound: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % bound
    };
    let graph = GraphStore::default();
    let label = graph.catalog().intern_label("N")?;
    let id = graph.catalog().intern_property("id")?;
    let weight = graph.catalog().intern_property("w")?;
    let kinds = [
        graph.catalog().intern_relationship_type("R")?,
        graph.catalog().intern_relationship_type("S")?,
    ];
    // Node ids are not in insertion order, so id order and dense order differ.
    for node in 1..=nodes {
        graph.insert_node(NodeInput {
            id: NodeId(nodes + 1 - node),
            layer: Layer::Observed,
            revision: 1,
            labels: vec![label],
            properties: vec![(id, ScalarValue::Integer((nodes + 1 - node) as i64))],
        })?;
    }
    for edge in 1..=edges {
        let source = next(nodes) + 1;
        let target = next(nodes) + 1;
        graph.insert_edge(EdgeInput {
            id: EdgeId(edges + 1 - edge),
            source: NodeId(source),
            target: NodeId(target),
            relationship_type: kinds[next(2) as usize],
            layer: Layer::Observed,
            revision: 1,
            properties: vec![(weight, ScalarValue::Integer(next(2) as i64 + 1))],
        })?;
    }
    Ok(graph)
}

fn run(graph: &GraphStore, query: &str, enumerate: bool) -> Result<ExecutionOutput> {
    shortest_paths::FORCE_ENUMERATION.with(|force| force.set(enumerate));
    let output = QueryEngine.execute(query, &mut context(graph));
    shortest_paths::FORCE_ENUMERATION.with(|force| force.set(false));
    output
}

const QUERIES: &[&str] = &[
    "MATCH p = ANY SHORTEST (a:N)-[*]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ALL SHORTEST (a:N)-[*]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ANY (a:N)-[*]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ANY SHORTEST (a:N)-[*]-(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ALL SHORTEST (a:N)-[*]-(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ANY SHORTEST (a:N)<-[:R*]-(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ALL SHORTEST (a:N)-[*1..3]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ANY SHORTEST (a:N)-[*0..2]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ALL SHORTEST (a:N)-[*..2]-(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH p = ALL SHORTEST (a:N)-[*{w: 1}]->(b:N) RETURN a.id AS a, b.id AS b, p",
    "MATCH ANY SHORTEST (a:N)-[r*]->(b:N) RETURN a.id AS a, b.id AS b, [x IN r | id(x)] AS rs",
    "MATCH ALL SHORTEST (a:N {id: 2})-[r:S*]-(b) RETURN a.id AS a, b.id AS b, [x IN r | id(x)] AS rs",
    "MATCH (s:N {id: 3}) MATCH p = ALL SHORTEST (s)-[*]->(b:N {id: 1}) RETURN p",
    "MATCH (x:N)-[e:R]->(y:N), p = ANY SHORTEST (a:N {id: 1})-[*]->(b) \
     RETURN id(e) AS e, b.id AS b, p",
    "MATCH (x:N)-[e]->(y:N), p = ALL SHORTEST (a:N {id: 2})-[*]-(b) \
     RETURN id(e) AS e, b.id AS b, p",
    "MATCH p = ANY SHORTEST (a:N)-[*]->(a) RETURN a.id AS a, p",
    "MATCH p = ALL SHORTEST (a:N)-[*]-(a) RETURN a.id AS a, p",
];

#[test]
fn breadth_first_shortest_paths_match_enumeration() -> Result<()> {
    let mut compared = 0_usize;
    for seed in 0..12_u64 {
        let graph = random_graph(seed, 6, 8 + seed % 3)?;
        for query in QUERIES {
            let enumerated = run(&graph, query, true)?;
            let searched = run(&graph, query, false)?;
            assert_eq!(
                searched.result.schema, enumerated.result.schema,
                "seed {seed}: {query}"
            );
            assert_eq!(
                searched.result.batches, enumerated.result.batches,
                "seed {seed}: {query}"
            );
            assert_eq!(
                searched.dependencies.entities.keys().collect::<Vec<_>>(),
                enumerated.dependencies.entities.keys().collect::<Vec<_>>(),
                "seed {seed}: dependencies differ for {query}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 12 * QUERIES.len());
    Ok(())
}

#[test]
fn breadth_first_shortest_paths_scale_past_enumeration() -> Result<()> {
    // A complete digraph on 9 nodes has far too many trails to enumerate within this test.
    let graph = GraphStore::default();
    let label = graph.catalog().intern_label("N")?;
    let id = graph.catalog().intern_property("id")?;
    let kind = graph.catalog().intern_relationship_type("R")?;
    for node in 1..=9_u64 {
        graph.insert_node(NodeInput {
            id: NodeId(node),
            layer: Layer::Observed,
            revision: 1,
            labels: vec![label],
            properties: vec![(id, ScalarValue::Integer(node as i64))],
        })?;
    }
    let mut edge = 0;
    for source in 1..=9_u64 {
        for target in 1..=9_u64 {
            if source != target {
                edge += 1;
                graph.insert_edge(EdgeInput {
                    id: EdgeId(edge),
                    source: NodeId(source),
                    target: NodeId(target),
                    relationship_type: kind,
                    layer: Layer::Observed,
                    revision: 1,
                    properties: Vec::new(),
                })?;
            }
        }
    }
    let started = std::time::Instant::now();
    let output = run(
        &graph,
        "MATCH p = ANY SHORTEST (a:N {id: 1})-[*]->(b:N) RETURN b.id AS b, length(p) AS hops",
        false,
    )?;
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    let rows = output
        .result
        .batches
        .iter()
        .map(|batch| batch.row_count)
        .sum::<usize>();
    // Every other node at one hop, plus the shortest cycle back to the start (two hops).
    assert_eq!(rows, 9);
    Ok(())
}

fn result_rows(output: &ExecutionOutput) -> Vec<Vec<ResultValue>> {
    let mut rows = Vec::new();
    for batch in &output.result.batches {
        for row in 0..batch.row_count {
            rows.push(
                batch
                    .columns
                    .iter()
                    .map(|column| column.values[row].clone())
                    .collect(),
            );
        }
    }
    rows
}

#[test]
fn limited_variable_length_matches_return_the_first_rows_of_full_enumeration() -> Result<()> {
    const LIMITED: &[&str] = &[
        "MATCH p = (a:N)-[*]->(b:N) RETURN a.id AS a, b.id AS b, p",
        "MATCH p = (a:N)-[*]-(b:N) RETURN a.id AS a, p",
        "MATCH (a:N {id: 2})-[r:R*0..3]-(b) RETURN b.id AS b, [x IN r | id(x)] AS rs",
        "MATCH p = (a:N)-[*2..]->(b:N {id: 1}) RETURN p",
        "MATCH p = ACYCLIC (a:N)-[*]->(b:N) RETURN p",
        "MATCH (x:N)-[e:S]->(y:N) MATCH p = (x)-[*]->(z) RETURN id(e) AS e, p",
    ];
    for seed in 0..10_u64 {
        let graph = random_graph(seed, 6, 8 + seed % 3)?;
        for query in LIMITED {
            let full = result_rows(&run(&graph, query, false)?);
            for limit in [0_usize, 1, 3, 7, 25] {
                let limited = result_rows(&run(&graph, &format!("{query} LIMIT {limit}"), false)?);
                let expected = full.iter().take(limit).cloned().collect::<Vec<_>>();
                assert_eq!(limited, expected, "seed {seed}: {query} LIMIT {limit}");
            }
        }
    }
    Ok(())
}

#[test]
fn a_limit_stops_variable_length_enumeration_early() -> Result<()> {
    // A complete digraph on 9 nodes: full enumeration of its trails would not finish here.
    let graph = GraphStore::default();
    let label = graph.catalog().intern_label("N")?;
    let kind = graph.catalog().intern_relationship_type("R")?;
    for node in 1..=9_u64 {
        graph.insert_node(NodeInput {
            id: NodeId(node),
            layer: Layer::Observed,
            revision: 1,
            labels: vec![label],
            properties: Vec::new(),
        })?;
    }
    let mut edge = 0;
    for source in 1..=9_u64 {
        for target in 1..=9_u64 {
            if source != target {
                edge += 1;
                graph.insert_edge(EdgeInput {
                    id: EdgeId(edge),
                    source: NodeId(source),
                    target: NodeId(target),
                    relationship_type: kind,
                    layer: Layer::Observed,
                    revision: 1,
                    properties: Vec::new(),
                })?;
            }
        }
    }
    let started = std::time::Instant::now();
    let output = run(
        &graph,
        "MATCH p = (a:N)-[*]->(b:N) RETURN length(p) AS hops LIMIT 100",
        false,
    )?;
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    let rows = result_rows(&output);
    assert_eq!(rows.len(), 100);
    Ok(())
}

#[test]
fn streamed_aggregation_matches_collected_groups() -> Result<()> {
    let queries = [
        "MATCH (n:N) RETURN count(*) AS c, count(n) AS e, sum(n.id) AS s, avg(n.id) AS a, min(n.id) AS lo, max(n.id) AS hi",
        "MATCH (n:N)-[r]->(m) RETURN n.id AS n, count(*) AS c, sum(r.w) AS s, avg(r.w) AS a, min(m.id) AS lo, max(m.id) AS hi ORDER BY n",
        "MATCH (n:N)-[r]->(m) RETURN type(r) AS t, count(DISTINCT m.id) AS d, sum(DISTINCT r.w) AS s, count(m) AS c ORDER BY t",
        "MATCH (n:N) OPTIONAL MATCH (n)-[r:S]->(m) RETURN n.id AS n, count(m) AS c, min(r.w) AS lo, avg(m.id) AS a ORDER BY n",
        "UNWIND [1, 2.5, null, 4, 2.5] AS x RETURN count(x) AS c, sum(x) AS s, avg(x) AS a, min(x) AS lo, max(x) AS hi, avg(DISTINCT x) AS d",
        "UNWIND [3, 'b', 1, null, 'a', true] AS x RETURN min(x) AS lo, max(x) AS hi, count(x) AS c",
        "UNWIND [] AS x RETURN count(*) AS c, sum(x) AS s, avg(x) AS a, min(x) AS lo",
        "UNWIND [] AS x RETURN x AS k, count(*) AS c",
        "UNWIND [1, 1, 2] AS x WITH x, count(*) AS c RETURN x, c, x * c AS p ORDER BY x",
        "MATCH (n:N) RETURN n.id % 2 AS parity, count(*) AS c, sum(n.id) AS s ORDER BY parity",
    ];
    for seed in 0..4_u64 {
        let graph = random_graph(seed, 7, 12)?;
        for (index, query) in queries.into_iter().enumerate() {
            let before = STREAMED_PROJECTIONS.with(std::cell::Cell::get);
            let streamed = result_rows(&run(&graph, query, false)?);
            // The first query is answered by the dedicated scan aggregate; every other one streams.
            assert_eq!(
                STREAMED_PROJECTIONS.with(std::cell::Cell::get) > before,
                index > 0,
                "{query}"
            );
            FORCE_COLLECTED_AGGREGATION.with(|force| force.set(true));
            let collected = run(&graph, query, false).map(|output| result_rows(&output));
            FORCE_COLLECTED_AGGREGATION.with(|force| force.set(false));
            assert_eq!(streamed, collected?, "seed {seed}: {query}");
        }
    }
    // A non-numeric sum fails the same way on both paths.
    let graph = random_graph(0, 3, 2)?;
    let query = "UNWIND [1, 'x'] AS v RETURN sum(v) AS s";
    let streamed = run(&graph, query, false).map(|_| ()).unwrap_err().code;
    FORCE_COLLECTED_AGGREGATION.with(|force| force.set(true));
    let collected = run(&graph, query, false).map(|_| ()).unwrap_err().code;
    FORCE_COLLECTED_AGGREGATION.with(|force| force.set(false));
    assert_eq!(streamed, collected);
    Ok(())
}

#[test]
fn shared_lists_copy_on_write_and_move_when_unshared() {
    let original: SharedList = (0..4)
        .map(|value| BindingValue::Value(ResultValue::Scalar(ScalarValue::Integer(value))))
        .collect();
    let mut changed = original.clone();
    // A clone shares the elements until one side writes.
    assert!(Arc::ptr_eq(&original.0, &changed.0));
    changed.push(BindingValue::Null);
    assert!(!Arc::ptr_eq(&original.0, &changed.0));
    assert_eq!(original.len(), 4);
    assert_eq!(changed.len(), 5);
    // An unshared list is consumed without copying its buffer.
    let buffer = changed.as_ptr();
    let values = changed.into_inner();
    assert_eq!(values.as_ptr(), buffer);

    let mut map = SharedMap::from(BTreeMap::from([("a".to_owned(), BindingValue::Null)]));
    let snapshot = map.clone();
    map.insert("b".to_owned(), BindingValue::Null);
    assert_eq!(snapshot.len(), 1);
    assert_eq!(map.len(), 2);
}

#[test]
fn a_list_shared_by_many_rows_changes_only_where_it_is_written() -> Result<()> {
    let graph = random_graph(1, 4, 4)?;
    let rows = result_rows(&run(
        &graph,
        "WITH [1, [2, 3], {k: 4}] AS l UNWIND [10, 20, 30] AS x \
         WITH l, x, l + x AS appended, [y IN l | y] AS copied \
         RETURN x, l, appended, copied, size(l) AS n ORDER BY x",
        false,
    )?);
    assert_eq!(rows.len(), 3);
    let original = rows[0][1].clone();
    for (index, row) in rows.iter().enumerate() {
        let ResultValue::List(appended) = &row[2] else {
            panic!("appended is a list")
        };
        assert_eq!(row[1], original, "row {index} kept the original list");
        assert_eq!(row[3], original, "row {index} copied the original list");
        assert_eq!(appended.len(), 4);
        assert_eq!(appended[3], row[0]);
        assert_eq!(row[4], ResultValue::Scalar(ScalarValue::Integer(3)));
    }
    Ok(())
}
