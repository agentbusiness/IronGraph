use super::*;
use crate::{
    engine::{BootstrappedNode, ExecutionClass, SingleNodeBootstrapConfig, open_standalone},
    graph::{EmbeddingDType, EmbeddingProfile, Similarity},
    protocol::{QueryExecutor, QueryStreamEvent},
};

/// Measures execution and the complete NDJSON pipeline on an imported, canonical flights graph.
/// Inference is paused identically across comparisons; no rows or properties are omitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "release throughput measurement; imports the bundled flights dataset"]
async fn full_flights_result_throughput() -> Result<()> {
    use futures::StreamExt;
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.paused.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder).await?;
    let database = boot.backend().as_ref().clone();
    let result = async {
        query_async(&database, "IMPORT DATASET flights").await?;
        for (name, statement, expected_rows) in [
            ("nodes", "USE flights MATCH (n) RETURN n", 13_859),
            ("route_ids", "USE flights MATCH (source)-[relationship]->(target) RETURN id(source), id(relationship), id(target)", 66_770),
            ("full_routes", "USE flights MATCH (source)-[relationship]->(target) RETURN source, relationship, target", 66_770),
        ] {
            let mut timings = Vec::new();
            let mut sizes = Vec::new();
            for repetition in 0..6 {
                let request: QueryRequest = serde_json::from_value(serde_json::json!({
                    "request_id": Uuid::nil(), "query": statement
                })).map_err(|error| Error::internal(error.to_string()))?;
                let (sender, mut body) = crate::protocol::ndjson_channel::<QueryStreamEvent>(8);
                let producer = database.clone();
                let started = Instant::now();
                let job = tokio::task::spawn_blocking(move || {
                    let mut rows = 0;
                    let mut values = 0;
                    producer.execute(request, &mut |event| {
                        if let QueryStreamEvent::Batch { row_count, columns, .. } = &event {
                            rows += row_count;
                            values += columns.iter().map(|column| column.values.len()).sum::<usize>();
                        }
                        sender.blocking_send(event)
                    })?;
                    Ok::<_, Error>((rows, values))
                });
                let mut bytes = 0;
                while let Some(chunk) = body.next().await {
                    bytes += chunk.expect("NDJSON body is infallible").len();
                }
                let elapsed = started.elapsed().as_micros();
                let (rows, values) = job.await.map_err(|error| Error::internal(error.to_string()))??;
                assert_eq!(rows, expected_rows);
                assert_eq!(values, expected_rows as usize * if name == "nodes" { 1 } else { 3 });
                if repetition > 0 {
                    timings.push(elapsed);
                    sizes.push(bytes);
                }
            }
            timings.sort_unstable();
            println!("FLIGHTS_THROUGHPUT name={name} rows={expected_rows} median_us={} min_us={} max_us={} bytes={}", timings[2], timings[0], timings[4], sizes[2]);
        }
        Ok::<_, Error>(())
    }.await;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    result?;
    println!("FULL FLIGHTS RESULTS VERIFIED");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_create_then_set_keeps_canonical_apply_healthy() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.paused.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT concurrent_set").await?;
    let writes = (0..16).map(|value| {
        let database = database.clone();
        tokio::spawn(async move {
            query_async(
                &database,
                &format!("USE concurrent_set UNWIND range(1,32) AS step CREATE (n:Parallel) SET n.value={value}, n.step=step RETURN count(*)"),
            ).await
        })
    }).collect::<Vec<_>>();
    for write in writes {
        write
            .await
            .map_err(|error| Error::internal(error.to_string()))??;
    }
    let rows = query_async(
        &database,
        "USE concurrent_set MATCH (n:Parallel) RETURN count(n)",
    )
    .await?;
    assert_eq!(rows[0][0]["value"], "512");
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_index_requests_terminate_and_guards_preserve_existing_schema() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.paused.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder).await?;
    let database = boot.backend().as_ref().clone();
    let result = async {
        query_async(&database, "CREATE PROJECT duplicate_indexes").await?;
        query_async(&database, "USE duplicate_indexes CREATE (:Document {body:'contract', value:1})").await?;
        for (kind, definition) in [
            ("", "FOR (n:Document) ON (n.value)"),
            ("RANGE ", "FOR (n:Document) ON (n.value)"),
            ("TEXT ", "FOR (n:Document) ON (n.body)"),
            ("EMBEDDING ", "FOR (n:Document) FROM n.body INTO n.vector USING MODEL default SIMILARITY COSINE"),
        ] {
            let name = format!("test_{}", kind.trim().to_lowercase());
            let create = format!("USE duplicate_indexes CREATE {kind}INDEX {name} {definition}");
            query_async(&database, &create).await?;
            let id = database.resolve_project_name("duplicate_indexes")?;
            let before = database.capture_canonical_project(id)?.0.indexes.optimizer_generation();
            let mut request: QueryRequest = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::new_v4(), "query": create
            })).map_err(|error| Error::internal(error.to_string()))?;
            request.deadline = Some(Instant::now() + Duration::from_secs(1));
            let db = database.clone();
            let started = Instant::now();
            let error = tokio::task::spawn_blocking(move || db.execute(request, &mut |_| Ok(())))
                .await.map_err(|error| Error::internal(error.to_string()))?
                .expect_err("unguarded duplicate must fail");
            assert_eq!(error.code, ErrorCode::QueryType);
            assert_eq!(error.message, "index already exists");
            assert!(started.elapsed() < Duration::from_secs(1));
            // Existing-name semantics ignore a different declaration, including absent schema.
            let guarded = format!("USE duplicate_indexes CREATE {kind}INDEX {name} IF NOT EXISTS {definition}");
            query_async(&database, &guarded).await?;
            assert_eq!(database.capture_canonical_project(id)?.0.indexes.optimizer_generation(), before);
        }
        let guarded = "USE duplicate_indexes CREATE INDEX concurrent IF NOT EXISTS FOR (n:Document) ON (n.value)";
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let db = database.clone();
            tasks.push(tokio::spawn(async move { query_async(&db, guarded).await }));
        }
        for task in tasks {
            task.await.map_err(|error| Error::internal(error.to_string()))??;
        }
        query_async(&database, "USE duplicate_indexes CREATE INDEX concurrent IF NOT EXISTS FOR (n:Absent) ON (n.absent)").await?;
        Ok::<_, Error>(())
    }.await;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    result
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relationship_scope_cleanup_retires_durable_pending_owner() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT cleanup").await?;
    query_async(&database, "USE cleanup CREATE (a:Symbol {name:'contract'}), (b:Symbol {name:'guitar'}), (a)-[:CALLS {body:'original'}]->(b)").await?;
    wait_embeddings(&database, "cleanup", &encoder).await?;
    wait_embedding_idle(&database).await?;
    let project = database.resolve_project_name("cleanup")?;
    let edge = database
        .capture_canonical_project(project)?
        .0
        .graph
        .edges()
        .next()
        .ok_or_else(|| Error::internal("missing cleanup fixture"))?
        .id()
        .0;
    let owner = super::super::embedding_jobs::EmbeddingOwner {
        project,
        kind: crate::types::EntityKind::Relationship,
        entity_id: edge,
    };
    encoder.entered.store(false, Ordering::Release);
    encoder.paused.store(true, Ordering::Release);
    query_async(
        &database,
        "USE cleanup MATCH ()-[r:CALLS]->() SET r.body='changed'",
    )
    .await?;
    wait_until(|| Ok(encoder.entered.load(Ordering::Acquire))).await?;
    assert!(
        database
            .0
            .records
            .get(&persistence::pending_key(owner))?
            .is_some()
    );
    query_async(
        &database,
        "USE cleanup ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS NONE",
    )
    .await?;
    scope_vector_count(&database, project, 0).await?;
    wait_until(|| {
        Ok(database
            .0
            .records
            .get(&persistence::pending_key(owner))?
            .is_none())
    })
    .await?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

async fn scope_vector_count(database: &Database, project: ProjectId, count: usize) -> Result<()> {
    wait_until(|| {
        let (live, _) = database.capture_canonical_project(project)?;
        Ok(live
            .indexes
            .vector_search_source(crate::graph::SEMANTIC_RELATIONSHIP_INDEX)
            .is_some_and(|(vectors, _)| vectors.len() == count)
            && !live.indexes.relationship_semantic_reconciliation_pending())
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn permanent_uniqueness_conflict_returns_without_autocommit_retry() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let boot = open(directory.path(), Arc::new(ContentEncoder::new()?)).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT uniqueness_termination").await?;
    query_async(
        &database,
        "USE uniqueness_termination CREATE (:Book {isbn:'same'})",
    )
    .await?;
    query_async(&database, "USE uniqueness_termination CREATE CONSTRAINT unique_isbn FOR (b:Book) REQUIRE b.isbn IS UNIQUE").await?;
    let mut request: QueryRequest = serde_json::from_value(serde_json::json!({
        "request_id": Uuid::new_v4(), "query": "USE uniqueness_termination CREATE (:Book {isbn:'same'})"
    })).map_err(|error| Error::internal(error.to_string()))?;
    request.deadline = Some(Instant::now() + Duration::from_secs(1));
    let worker = database.clone();
    let error = tokio::task::spawn_blocking(move || worker.execute(request, &mut |_| Ok(())))
        .await
        .map_err(|error| Error::internal(error.to_string()))?
        .expect_err("duplicate must be rejected without retrying to the deadline");
    assert_eq!(error.code, ErrorCode::TransactionConflict);
    assert!(!error.retryable);
    let rows = query_async(
        &database,
        "USE uniqueness_termination MATCH (n:Book) RETURN count(n)",
    )
    .await?;
    assert_eq!(rows[0][0]["value"], "1");
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relationship_scope_excludes_cleans_widens_and_survives_reopen() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT scoped").await?;
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS NONE",
    )
    .await?;
    query_async(&database, "USE scoped CREATE (a:Symbol {name:'contract'}), (b:Symbol {name:'guitar'}), (a)-[:CALLS]->(b), (a)-[:DESCRIBES {body:'contract'}]->(b)").await?;
    let project = database.resolve_project_name("scoped")?;
    scope_vector_count(&database, project, 0).await?;
    assert!(!encoder.inputs.lock().iter().any(|text| text.contains('→')));
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL",
    )
    .await?;
    scope_vector_count(&database, project, 2).await?;
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL EXCEPT CALLS, `Future Type`",
    )
    .await?;
    // Search exclusion is immediate, independently of background vector removal.
    let results = query_async(&database, "USE scoped SEARCH r IN (EMBEDDING INDEX semantic_relationships FOR TEXT 'contract' USING EXACT LIMIT 10) SCORE AS score RETURN type(r)").await?;
    assert!(results.iter().all(|row| row[0]["value"] == "DESCRIBES"));
    scope_vector_count(&database, project, 1).await?;
    let statuses = query_async(&database, "USE scoped SHOW INDEXES").await?;
    assert!(statuses.iter().any(|row| {
        row[0]["value"] == "semantic_relationships"
            && row[4]["value"]
                .as_str()
                .is_some_and(|value| value.contains("CALLS"))
            && row[5]["value"] == "complete"
    }));
    let revision = database
        .capture_canonical_project(project)?
        .0
        .indexes
        .relationship_semantic_revision();
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL EXCEPT CALLS, `Future Type`",
    )
    .await?;
    assert_eq!(
        revision,
        database
            .capture_canonical_project(project)?
            .0
            .indexes
            .relationship_semantic_revision()
    );
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    drop(database);
    drop(boot);
    let reopened = open(directory.path(), encoder.clone()).await?;
    let database = reopened.backend().as_ref().clone();
    let live = database.capture_canonical_project(project)?.0;
    assert!(!live.indexes.relationship_semantic_included("CALLS"));
    assert!(!live.indexes.relationship_semantic_included("Future Type"));
    drop(live);
    query_async(&database, "USE scoped CREATE (a:Symbol {name:'new'}), (b:Symbol {name:'next'}), (a)-[:`Future Type`]->(b)").await?;
    query_async(
        &database,
        "USE scoped MATCH (n:Symbol {name:'contract'}) SET n.name='renamed'",
    )
    .await?;
    scope_vector_count(&database, project, 1).await?;
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL",
    )
    .await?;
    scope_vector_count(&database, project, 3).await?;
    query_async(
        &database,
        "USE scoped ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS NONE",
    )
    .await?;
    scope_vector_count(&database, project, 0).await?;
    query_async(&database, "USE scoped MATCH (n) DETACH DELETE n").await?;
    database.shutdown_embedding_jobs().await?;
    reopened.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relationship_scope_cancels_inflight_vectors_and_recovers_pending_widening() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT raced").await?;
    query_async(
        &database,
        "USE raced CREATE (:Symbol {name:'contract'}), (:Symbol {name:'guitar'})",
    )
    .await?;
    wait_embeddings(&database, "raced", &encoder).await?;
    wait_embedding_idle(&database).await?;
    encoder.entered.store(false, Ordering::Release);
    encoder.paused.store(true, Ordering::Release);
    query_async(&database, "USE raced MATCH (a:Symbol {name:'contract'}), (b:Symbol {name:'guitar'}) CREATE (a)-[:CALLS]->(b)").await?;
    wait_until(|| Ok(encoder.entered.load(Ordering::Acquire))).await?;
    query_async(
        &database,
        "USE raced ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS NONE",
    )
    .await?;
    let project = database.resolve_project_name("raced")?;
    scope_vector_count(&database, project, 0).await?;
    // Widen while inference is paused, then stop before catch-up can finish.
    query_async(
        &database,
        "USE raced ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL",
    )
    .await?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    drop(database);
    drop(boot);
    encoder.paused.store(false, Ordering::Release);
    let restored = open(directory.path(), encoder).await?;
    let database = restored.backend().as_ref().clone();
    scope_vector_count(&database, project, 1).await?;
    database.shutdown_embedding_jobs().await?;
    restored.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embedding_fair_poison_owner_keeps_durable_retry_across_reopen() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.fail_poison.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    query_async(database, "CREATE PROJECT fairness").await?;
    query_async(
        database,
        "USE fairness CREATE (:Document {body:'poison-owner contract'})",
    )
    .await?;
    query_async(database, "USE fairness UNWIND range(1,1000) AS id CREATE (:Document {id:id,body:'healthy contract'})").await?;
    let project = database.resolve_project_name("fairness")?;
    let (live, _) = database.capture_canonical_project(project)?;
    let count = || {
        live.indexes
            .vector_search_source(crate::graph::SEMANTIC_NODE_INDEX)
            .map_or(0, |(vectors, _)| vectors.len())
    };
    tokio::time::timeout(Duration::from_secs(20), async {
        while count() != 1000 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .map_err(|_| Error::internal("poison owner starved healthy durable work"))?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().flush_persistence().await?;
    let body = live.graph.catalog().intern_property("body")?;
    let poison = live
        .graph
        .nodes()
        .find(|node| {
            node.property(body) == Some(ScalarValue::String("poison-owner contract".into()))
        })
        .ok_or_else(|| Error::internal("poison fixture absent"))?
        .id();
    let key = persistence::pending_key(super::super::embedding_jobs::EmbeddingOwner {
        project,
        kind: crate::types::EntityKind::Node,
        entity_id: poison.0,
    });
    assert!(
        database.0.records.get(&key)?.is_some(),
        "failure must not acknowledge/remove pending work"
    );
    drop(live);
    boot.runtime().shutdown().await?;
    drop(boot);
    let boot = open(directory.path(), encoder.clone()).await?;
    assert!(boot.backend().0.records.get(&key)?.is_some());
    encoder.fail_poison.store(false, Ordering::Release);
    let (live, _) = boot.backend().capture_canonical_project(project)?;
    tokio::time::timeout(Duration::from_secs(20), async {
        while live
            .indexes
            .vector_search_source(crate::graph::SEMANTIC_NODE_INDEX)
            .map_or(0, |(vectors, _)| vectors.len())
            != 1001
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .map_err(|_| Error::internal("recovered failed owner was not retried"))?;
    boot.backend().shutdown_embedding_jobs().await?;
    boot.runtime().flush_persistence().await?;
    assert!(boot.backend().0.records.get(&key)?.is_none());
    boot.runtime().shutdown().await?;
    Ok(())
}

struct ContentEncoder {
    profile: EmbeddingProfile,
    inputs: parking_lot::Mutex<Vec<String>>,
    paused: AtomicBool,
    entered: AtomicBool,
    fail_poison: AtomicBool,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embedding_fair_failed_cold_seed_does_not_starve_other_projects() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.fail_poison.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    *database.0.text_embedding.write() = None;
    for name in ["cold_a", "cold_b"] {
        query_async(database, &format!("CREATE PROJECT {name}")).await?;
        query_async(database,&format!("USE {name} UNWIND range(1,10) AS id CREATE (:Document {{id:id,body:'healthy contract'}})")).await?;
    }
    query_async(
        database,
        "USE cold_a CREATE (:Document {body:'poison-owner contract'})",
    )
    .await?;
    database.bind_text_embedding(encoder.clone())?;
    for name in ["cold_a", "cold_b"] {
        let project = database.resolve_project_name(name)?;
        database.initialize_automatic_semantic(project)?;
        let (live, _) = database.capture_canonical_project(project)?;
        tokio::time::timeout(Duration::from_secs(20), async {
            while live
                .indexes
                .vector_search_source(crate::graph::SEMANTIC_NODE_INDEX)
                .map_or(0, |(vectors, _)| vectors.len())
                != 10
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .map_err(|_| Error::internal("failed cold seed starved another owner/project"))?;
    }
    encoder.fail_poison.store(false, Ordering::Release);
    let (live, _) = database.capture_canonical_project(database.resolve_project_name("cold_a")?)?;
    tokio::time::timeout(Duration::from_secs(20), async {
        while live
            .indexes
            .vector_search_source(crate::graph::SEMANTIC_NODE_INDEX)
            .map_or(0, |(vectors, _)| vectors.len())
            != 11
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .map_err(|_| Error::internal("failed cold seed was discarded instead of retried"))?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relationship_scope_works_without_encoder_and_rejects_stale_publication() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    *database.0.text_embedding.write() = None;
    query_async(&database, "CREATE PROJECT disabled_scope").await?;
    query_async(
        &database,
        "USE disabled_scope ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS NONE",
    )
    .await?;
    query_async(&database, "USE disabled_scope CREATE (a:Symbol {name:'contract'}), (b:Symbol {name:'guitar'}), (a)-[:CALLS]->(b)").await?;
    database.bind_text_embedding(encoder.clone())?;
    let project = database.resolve_project_name("disabled_scope")?;
    scope_vector_count(&database, project, 0).await?;
    let (live, _) = database.capture_canonical_project(project)?;
    let stale_scope = live.indexes.relationship_semantic_revision();
    drop(live);
    query_async(
        &database,
        "USE disabled_scope ALTER AUTOMATIC SEMANTIC SET RELATIONSHIPS ALL",
    )
    .await?;
    scope_vector_count(&database, project, 1).await?;
    let (live, snapshot) = database.capture_canonical_project(project)?;
    let owner = live
        .graph
        .edges()
        .next()
        .ok_or_else(|| Error::internal("missing fixture edge"))?
        .id()
        .0;
    drop(live);
    // An old cleanup result must not remove the newly included relationship vector.
    let error = database
        .commit_scoped_from(
            DatabaseMutation::Graph {
                project,
                validation: MutationValidation {
                    snapshot,
                    dependencies: TransactionDependencies::default(),
                    relationship_scope_revision: Some(stale_scope),
                },
                graph: Vec::new(),
                temporal: Vec::new(),
                vectors: vec![ResolvedVectorMutation::Remove {
                    property: crate::graph::SEMANTIC_RELATIONSHIP_PROPERTY,
                    entity_id: owner,
                    revision: 1,
                }],
                administrative: None,
            },
            MutationKind::Graph,
            Some(project),
            Some(Uuid::new_v4()),
            AdmissionClass::Control,
            CommitAcknowledgement::Published,
            ConnectionId::new(),
            None,
        )
        .expect_err("ordered publication must fence stale scope work");
    assert_eq!(error.code, ErrorCode::TransactionConflict);
    scope_vector_count(&database, project, 1).await?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn temporal_transaction_clock_stays_fixed_across_statements() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let boot = open(directory.path(), Arc::new(ContentEncoder::new()?)).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT clocks").await?;
    let project = database.resolve_project_name("clocks")?;
    let worker = database.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut tx = worker.begin(Some(project), None, CommitAcknowledgement::Published)?;
        let mut samples = Vec::new();
        for _ in 0..2 {
            let request: QueryRequest = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::new_v4(), "project_id": project,
                "query": "RETURN datetime.transaction() AS transactionClock, datetime.statement() AS statementClock"
            })).map_err(|error| Error::internal(error.to_string()))?;
            tx.run(request, &mut |event| {
                if let QueryStreamEvent::Batch { columns, .. } = event {
                    samples.push((
                        serde_json::to_value(&columns[0].values[0]).map_err(|error| Error::internal(error.to_string()))?,
                        serde_json::to_value(&columns[1].values[0]).map_err(|error| Error::internal(error.to_string()))?,
                    ));
                }
                Ok(())
            })?;
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].0, samples[1].0);
        assert_ne!(samples[0].1, samples[1].1);
        tx.rollback()?;
        Ok(())
    }).await.map_err(|error| Error::internal(error.to_string()))??;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

impl ContentEncoder {
    fn new() -> Result<Self> {
        Ok(Self {
            profile: EmbeddingProfile::new(
                [21; 32],
                [22; 32],
                4,
                EmbeddingDType::F16,
                true,
                Similarity::Cosine,
            )?,
            inputs: parking_lot::Mutex::new(Vec::new()),
            paused: AtomicBool::new(false),
            entered: AtomicBool::new(false),
            fail_poison: AtomicBool::new(false),
        })
    }
}

impl TextEmbedding for ContentEncoder {
    fn profile(&self) -> &EmbeddingProfile {
        &self.profile
    }
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let lower = text.to_lowercase();
        if self.fail_poison.load(Ordering::Acquire) && lower.contains("poison-owner") {
            return Err(Error::new(
                ErrorCode::EmbeddingUnavailable,
                "injected owner failure",
            ));
        }
        let mut vector = vec![
            0.1,
            f32::from(lower.contains("contract")),
            f32::from(lower.contains("guitar")),
            f32::from(lower.contains("table")),
        ];
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        for value in &mut vector {
            *value /= norm;
        }
        Ok(vector)
    }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.inputs.lock().extend_from_slice(texts);
        texts.iter().map(|text| self.embed(text)).collect()
    }
    fn index_windows(&self, text: &str) -> Result<Vec<String>> {
        Ok(text.split("|span|").map(str::to_owned).collect())
    }
    fn embed_batch_cancellable(
        &self,
        texts: &[String],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.entered.store(true, Ordering::Release);
        while self.paused.load(Ordering::Acquire) {
            if cancelled() {
                return Err(Error::new(ErrorCode::Cancelled, "test inference cancelled"));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        if cancelled() {
            return Err(Error::new(ErrorCode::Cancelled, "test inference cancelled"));
        }
        self.embed_batch(texts)
    }
}

async fn open(path: &Path, encoder: Arc<ContentEncoder>) -> Result<BootstrappedNode<Database>> {
    let boot = open_standalone(
        path,
        SingleNodeBootstrapConfig {
            execution_class: ExecutionClass::Cpu,
            startup_timeout: Duration::from_secs(30),
        },
        |path, identity| {
            Ok(Arc::new(Database::open_backend(
                path,
                usize::MAX,
                Duration::ZERO,
                identity,
            )?))
        },
    )
    .await?;
    boot.backend()
        .bind_runtime(Arc::downgrade(boot.runtime()))?;
    boot.backend().bind_text_embedding(encoder)?;
    Ok(boot)
}

fn query(database: &Database, statement: &str) -> Result<Vec<Vec<serde_json::Value>>> {
    let request: QueryRequest = serde_json::from_value(
        serde_json::json!({ "request_id": Uuid::new_v4(), "query": statement }),
    )
    .map_err(|error| Error::internal(error.to_string()))?;
    let mut rows = Vec::new();
    database
        .execute(request, &mut |event| {
            match event {
                QueryStreamEvent::Batch {
                    row_count, columns, ..
                } => {
                    for row in 0..row_count as usize {
                        rows.push(
                            columns
                                .iter()
                                .map(|column| {
                                    serde_json::to_value(&column.values[row])
                                        .map_err(|error| Error::internal(error.to_string()))
                                })
                                .collect::<Result<Vec<_>>>()?,
                        );
                    }
                }
                QueryStreamEvent::Error { code, message, .. } => {
                    return Err(Error::new(code, message));
                }
                _ => {}
            }
            Ok(())
        })
        .map_err(|error| Error::new(error.code, format!("{statement}: {}", error.message)))?;
    Ok(rows)
}

async fn wait_until(mut ready: impl FnMut() -> Result<bool>) -> Result<()> {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if ready()? {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .map_err(|_| Error::internal("asynchronous semantic completion timed out"))?
}

async fn query_async(database: &Database, statement: &str) -> Result<Vec<Vec<serde_json::Value>>> {
    let database = database.clone();
    let statement = statement.to_owned();
    tokio::task::spawn_blocking(move || {
        std::thread::spawn(move || query(&database, &statement))
            .join()
            .map_err(|_| Error::internal("external synchronous query caller panicked"))?
    })
    .await
    .map_err(|e| Error::internal(format!("query worker failed: {e}")))?
}

async fn wait_embeddings(database: &Database, name: &str, encoder: &ContentEncoder) -> Result<()> {
    let project = database.resolve_project_name(name)?;
    database.initialize_automatic_semantic(project)?;
    wait_until(|| {
        let (live, _) = database.capture_canonical_project(project)?;
        for (kind, index, count) in [
            (
                crate::types::EntityKind::Node,
                crate::graph::SEMANTIC_NODE_INDEX,
                live.graph.node_count(),
            ),
            (
                crate::types::EntityKind::Relationship,
                crate::graph::SEMANTIC_RELATIONSHIP_INDEX,
                live.graph.edge_count(),
            ),
        ] {
            let Some((vectors, _)) = live.indexes.vector_search_source(index) else {
                return Ok(false);
            };
            if vectors.len() != count {
                return Ok(false);
            }
            let ids = match kind {
                crate::types::EntityKind::Node => {
                    live.graph.nodes().map(|row| row.id().0).collect::<Vec<_>>()
                }
                crate::types::EntityKind::Relationship => {
                    live.graph.edges().map(|row| row.id().0).collect::<Vec<_>>()
                }
            };
            for id in ids {
                let Some(text) = crate::graph::semantic_owner_text(&live.graph, kind, id)? else {
                    continue;
                };
                let Some(vector) = vectors.vector_for(id) else {
                    return Ok(false);
                };
                let windows = encoder.index_windows(&text)?;
                let expected =
                    encoder.embed(windows.first().map_or(text.as_str(), String::as_str))?;
                if vector.len() != expected.len()
                    || vector
                        .iter()
                        .zip(expected)
                        .any(|(actual, expected)| (actual - expected).abs() > 0.002)
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    })
    .await
    .map_err(|error| {
        let details = database
            .capture_canonical_project(project)
            .map(|(live, _)| {
                let nodes = live
                    .indexes
                    .vector_search_source(crate::graph::SEMANTIC_NODE_INDEX)
                    .map_or(0, |(column, _)| column.len());
                let edges = live
                    .indexes
                    .vector_search_source(crate::graph::SEMANTIC_RELATIONSHIP_INDEX)
                    .map_or(0, |(column, _)| column.len());
                format!(
                    "{} nodes / {} vectors, {} relationships / {} vectors",
                    live.graph.node_count(),
                    nodes,
                    live.graph.edge_count(),
                    edges
                )
            })
            .unwrap_or_else(|error| error.to_string());
        Error::internal(format!(
            "{name}: {error}; {details}; {} encoder inputs",
            encoder.inputs.lock().len()
        ))
    })
}

async fn wait_embedding_idle(database: &Database) -> Result<()> {
    wait_until(|| {
        Ok(database
            .0
            .embedding_jobs
            .get()
            .is_some_and(|queue| queue.is_idle()))
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_bundled_example_imports_with_paused_inference_and_parallel_reads() -> Result<()> {
    for dataset in super::super::dataset_loader::DATASETS {
        let directory = tempfile::tempdir()?;
        let encoder = Arc::new(ContentEncoder::new()?);
        encoder.paused.store(true, Ordering::Release);
        let boot = open(directory.path(), encoder.clone()).await?;
        let database = boot.backend().as_ref().clone();
        let importer = database.clone();
        let statement = format!("IMPORT DATASET {}", dataset.name);
        let started = Instant::now();
        let import = tokio::spawn(async move { query_async(&importer, &statement).await });
        let mut reads = 0;
        while !import.is_finished() {
            tokio::time::timeout(
                Duration::from_secs(2),
                query_async(&database, "SHOW PROJECTS"),
            )
            .await
            .map_err(|_| {
                Error::internal("parallel catalog read stalled during dataset ingestion")
            })??;
            reads += 1;
            tokio::task::yield_now().await;
        }
        let outcome = import
            .await
            .map_err(|error| Error::internal(error.to_string()))?;
        let verification = outcome.and_then(|_| {
            let project = QueryExecutor::resolve_project(&database, dataset.name)?;
            let (live, _) = database.capture_canonical_project(project)?;
            let nodes = live.graph.node_count() as u64;
            let relationships = live.graph.edge_count() as u64;
            if nodes != dataset.nodes || relationships != dataset.relationships || reads == 0 {
                return Err(Error::internal(format!(
                    "{} import: {nodes} nodes / {relationships} relationships / {reads} concurrent reads; expected {} / {}",
                    dataset.name, dataset.nodes, dataset.relationships
                )));
            }
            println!(
                "EXAMPLE IMPORT PASS {}: {} nodes, {} relationships, {} concurrent reads, {:.3}s",
                dataset.name,
                dataset.nodes,
                dataset.relationships,
                reads,
                started.elapsed().as_secs_f64()
            );
            Ok(())
        });
        database.shutdown_embedding_jobs().await?;
        boot.runtime().shutdown().await?;
        verification?;
    }
    println!("ALL BUNDLED EXAMPLES IMPORTED WITH PAUSED INFERENCE AND PARALLEL READS");
    Ok(())
}

async fn verify() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    query(database, "CREATE PROJECT automatic")?;
    query(
        database,
        "USE automatic CREATE (p:Person {name:'Ada'}), (d:Document {title:'Handbook', body:'complete document prose'}), (e:Email {subject:'Greetings', body:'meeting notes'}), (t:Table {title:'table inventory', rows:['chair','desk'], quantities:[12,7]}), (c:CalendarPlan {title:'Workshop', starts_at:date('2026-09-20')}), (task:Task {title:'Prepare workshop', metadata:'guitar secret noise'}), (n:Place {name:'Studio'}), (task)-[:ASSIGNED_TO {description:'contract negotiation responsibility'}]->(p), (e)-[:ABOUT]->(c), (c)-[:LOCATED_IN]->(n)",
    )?;
    wait_embeddings(database, "automatic", &encoder).await?;
    let all = query(
        database,
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 100) SCORE AS score RETURN entity, score",
    )?;
    assert_eq!(
        all.len(),
        10,
        "all seven nodes and three relationships appear exactly once: {all:?}"
    );
    assert_eq!(all[0][0]["type"], "relationship");
    assert!(all[0][0].to_string().contains("contract negotiation"));
    let scores = all
        .iter()
        .map(|row| row[1]["value"].as_f64().unwrap())
        .collect::<Vec<_>>();
    assert!(scores.windows(2).all(|pair| pair[0] >= pair[1]));
    let reranked = query(
        database,
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'table' LIMIT 100) SCORE AS initial SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 100) SCORE AS score RETURN entity, score",
    )?;
    assert_eq!(
        reranked.len(),
        10,
        "repeated mixed search preserves both identity namespaces"
    );
    assert_eq!(reranked[0][0]["type"], "relationship");
    let written = query(
        database,
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 1) SCORE AS score SET entity.reviewed = true RETURN entity, score",
    )?;
    assert_eq!(written.len(), 1);
    assert_eq!(written[0][0]["type"], "relationship");
    assert!(
        encoder
            .inputs
            .lock()
            .iter()
            .all(|text| !text.contains("secret noise") && !text.contains("created_at"))
    );
    let matched = query(
        database,
        "USE automatic MATCH (n) SEARCH n IN (EMBEDDING INDEX semantic_nodes FOR TEXT 'table' LIMIT 3) SCORE AS score RETURN n, score",
    )?;
    assert_eq!(
        matched.len(),
        3,
        "MATCH must not duplicate the top-k for every input node"
    );
    assert!(matched[0][0].to_string().contains("inventory"));
    let edges = query(
        database,
        "USE automatic MATCH ()-[r]->() SEARCH r IN (EMBEDDING INDEX semantic_relationships FOR TEXT 'contract' LIMIT 2) SCORE AS score RETURN r, score",
    )?;
    assert_eq!(edges.len(), 2);
    wait_embeddings(database, "automatic", &encoder).await?;
    wait_embedding_idle(database).await?;
    let before = encoder.inputs.lock().len();
    query(
        database,
        "USE automatic MATCH (n:Task) SET n.updated_at = 'guitar secret metadata'",
    )?;
    wait_embedding_idle(database).await?;
    assert_eq!(
        encoder.inputs.lock().len(),
        before,
        "metadata-only changes must not invoke encoder"
    );
    query(
        database,
        "USE automatic MATCH ()-[r:ASSIGNED_TO]->() SET r.description = 'guitar lesson responsibility'",
    )?;
    wait_embeddings(database, "automatic", &encoder).await?;
    let top = query(
        database,
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'guitar' LIMIT 1) SCORE AS score RETURN entity, score",
    )?;
    assert!(top[0][0].to_string().contains("guitar lesson"));
    let project = database.resolve_project_name("automatic")?;
    let mut transaction = database.begin(Some(project), None, CommitAcknowledgement::Published)?;
    for (statement, expected_rows) in [
        (
            "MATCH (p:Person) CREATE (draft:Draft {title:'contract draft'})-[:FOR]->(p)",
            0,
        ),
        (
            "SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 100) SCORE AS score RETURN entity, score",
            10,
        ),
        ("MATCH (n:Draft) RETURN n.title", 1),
    ] {
        let request = serde_json::from_value(serde_json::json!({"request_id":Uuid::new_v4(), "project_id":project, "query":statement}))
            .map_err(|error| Error::internal(error.to_string()))?;
        let mut rows = 0;
        transaction.run(request, &mut |event| {
            match event {
                QueryStreamEvent::Batch { row_count, .. } => rows += row_count,
                QueryStreamEvent::Error { code, message, .. } => {
                    return Err(Error::new(code, message));
                }
                _ => {}
            }
            Ok(())
        })?;
        assert_eq!(
            rows, expected_rows,
            "transaction reads its graph journal while vectors update only after commit"
        );
    }
    transaction.rollback()?;
    assert_eq!(query(database, "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 100) SCORE AS score RETURN entity")?.len(), 10, "rolled-back vectors never become visible");
    let (canonical, _) = database.capture_canonical_project(project)?;
    assert_eq!(
        canonical.graph.node_count() + canonical.graph.edge_count(),
        10
    );
    database
        .write_binding()?
        .runtime
        .upgrade()
        .ok_or_else(|| Error::internal("runtime closed"))?
        .flush_persistence()
        .await?;
    query(
        database,
        "USE automatic MATCH (n:Document) SET n.body = 'contract durable content'",
    )?;
    wait_embeddings(database, "automatic", &encoder).await?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    drop(boot);
    let before_reopen = encoder.inputs.lock().len();
    encoder.paused.store(true, Ordering::Release);
    let restored = open(directory.path(), encoder.clone()).await?;
    let found = query(
        restored.backend(),
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 1) SCORE AS score RETURN entity, score",
    )?;
    assert!(found[0][0].to_string().contains("durable content"));
    assert_eq!(
        encoder.inputs.lock().len(),
        before_reopen,
        "persisted vectors are readable before asynchronous recovery inference completes"
    );
    encoder.paused.store(false, Ordering::Release);
    wait_embeddings(restored.backend(), "automatic", &encoder).await?;
    wait_embedding_idle(restored.backend()).await?;
    assert_eq!(
        encoder.inputs.lock().len(),
        before_reopen,
        "completed recovery cold pass reuses all current persisted vectors"
    );
    query(
        restored.backend(),
        "USE automatic MATCH (p:Person) DETACH DELETE p",
    )?;
    wait_embeddings(restored.backend(), "automatic", &encoder).await?;
    let remaining = query(
        restored.backend(),
        "USE automatic SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'guitar' LIMIT 100) SCORE AS score RETURN entity, score",
    )?;
    assert_eq!(remaining.len(), 8);
    assert!(
        remaining
            .iter()
            .all(|row| !row[0].to_string().contains("guitar lesson"))
    );
    restored.runtime().shutdown().await?;
    println!(
        "automatic semantic integration verified on canonical CPU: all owner kinds, ranked limits, edits, metadata, record recovery and detach deletion"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn automatic_semantic_cpu() -> Result<()> {
    verify().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn durable_pending_owner_commit_wakes_idle_embedding_worker() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    // Complete the sole startup recovery scan before creating any owner.
    wait_embedding_idle(database).await?;
    query(database, "CREATE PROJECT durable_wakeup")?;
    query(
        database,
        "USE durable_wakeup CREATE (:Document {body:'contract durable notification'})",
    )?;
    boot.runtime().flush_persistence().await?;
    wait_embeddings(database, "durable_wakeup", &encoder).await?;
    wait_embedding_idle(database).await?;
    assert!(
        encoder
            .inputs
            .lock()
            .iter()
            .any(|text| text.contains("contract durable notification"))
    );
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pending_owner_whose_revision_moved_without_new_work_is_still_embedded() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    wait_embedding_idle(database).await?;
    query_async(database, "CREATE PROJECT moved_revision").await?;
    // Hold the worker inside inference on one owner.
    encoder.entered.store(false, Ordering::Release);
    encoder.paused.store(true, Ordering::Release);
    query_async(
        database,
        "USE moved_revision CREATE (:Document {body:'guitar blocker'})",
    )
    .await?;
    wait_until(|| Ok(encoder.entered.load(Ordering::Acquire)))
        .await
        .map_err(|e| Error::internal(format!("blocking owner never reached inference: {e}")))?;
    // While it waits, another owner is created (pending at its first revision), then only an
    // operational field changes: the revision advances, but no new semantic work is recorded.
    query_async(
        database,
        "USE moved_revision CREATE (:Document {body:'table target'})",
    )
    .await?;
    query_async(
        database,
        "USE moved_revision MATCH (n:Document {body:'table target'}) SET n.updated_at = 1",
    )
    .await?;
    encoder.paused.store(false, Ordering::Release);
    wait_embeddings(database, "moved_revision", &encoder)
        .await
        .map_err(|e| Error::internal(format!("owner with a moved revision was dropped: {e}")))?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_dataset_import_leaves_no_partial_project() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    encoder.paused.store(true, Ordering::Release);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().clone();
    let request: QueryRequest = serde_json::from_value(serde_json::json!({
        "request_id": Uuid::new_v4(),
        "query": "IMPORT DATASET dblp",
    }))
    .map_err(|error| Error::internal(error.to_string()))?;
    let cancellation = request.cancellation.clone();
    let importer = {
        let database = database.clone();
        std::thread::spawn(move || {
            database.import_example_dataset(&request, "dblp", &mut |_| Ok(()))
        })
    };
    // Cancel only after the project exists, so cleanup is what removes it.
    wait_until(|| Ok(database.resolve_project_name("dblp").is_ok()))
        .await
        .map_err(|e| Error::internal(format!("import never created its project: {e}")))?;
    cancellation.cancel();
    let result = tokio::task::spawn_blocking(move || importer.join())
        .await
        .map_err(|error| Error::internal(error.to_string()))?
        .map_err(|_| Error::internal("importer panicked"))?;
    assert!(
        result.is_err(),
        "a cancelled import must not report success"
    );
    assert!(
        database.resolve_project_name("dblp").is_err(),
        "a cancelled import must remove its partial project"
    );
    encoder.paused.store(false, Ordering::Release);
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn retrieval_span_record_recovery_and_query_methods() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    query(database, "CREATE PROJECT span_retrieval")?;
    let body = format!(
        "{}|span|{}",
        "contract ".repeat(1024),
        "guitar ".repeat(1024)
    );
    query(
        database,
        &format!(
            "USE span_retrieval CREATE (d:Document {{name:'Mixed document', body:'{body}'}}), (p:Person {{name:'Ada'}}), (d)-[:ABOUT {{description:'guitar tuition'}}]->(p)"
        ),
    )?;
    wait_embeddings(database, "span_retrieval", &encoder).await?;
    wait_embedding_idle(database).await?;
    let statement = "USE span_retrieval MATCH (entity:Document) SEARCH entity IN (EMBEDDING INDEX semantic_nodes FOR TEXT 'guitar' USING EXACT LIMIT 1) SCORE AS score RETURN entity.body, score";
    let before = query(database, statement)?;
    assert_eq!(before.len(), 1);
    assert_eq!(before[0][0]["value"], body);
    assert!(
        before[0][1]["value"].as_f64().unwrap_or_default() > 0.99,
        "the matching span must not be diluted by an unrelated window"
    );
    let encoded_windows = encoder.inputs.lock().len();
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    drop(boot);

    let restored = open(directory.path(), encoder.clone()).await?;
    let database = restored.backend();
    wait_embedding_idle(database).await?;
    assert_eq!(
        query(database, statement)?,
        before,
        "durable records restore owner spans"
    );
    assert_eq!(
        encoder.inputs.lock().len(),
        encoded_windows,
        "durable span vectors must not require another inference pass"
    );
    for method in ["EXACT", "PREFIX", "ADAPTIVE", "QUANTIZED"] {
        let search = format!(
            "USE span_retrieval MATCH (entity:Document) SEARCH entity IN (EMBEDDING INDEX semantic_nodes FOR TEXT 'guitar' USING {method} LIMIT 1) SCORE AS score RETURN entity.body, score"
        );
        if method == "PREFIX" {
            assert!(
                query(database, &search).is_err(),
                "an untrained fake encoder cannot opt into prefix search"
            );
        } else {
            assert_eq!(query(database, &search)?, before, "method {method}");
        }
    }
    let evidence = query(
        database,
        "USE span_retrieval SEARCH r IN (EMBEDDING INDEX semantic_relationships FOR HYBRID TEXT 'guitar' USING EXACT LIMIT 1) SCORE AS score EVIDENCE AS evidence RETURN r, evidence",
    )?;
    assert_eq!(evidence.len(), 1);
    assert_eq!(evidence[0][0]["type"], "relationship");
    assert_eq!(evidence[0][1]["type"], "path");
    database
        .write_binding()?
        .runtime
        .upgrade()
        .ok_or_else(|| Error::internal("runtime closed"))?
        .flush_persistence()
        .await?;
    database.shutdown_embedding_jobs().await?;
    restored.runtime().shutdown().await?;
    drop(restored);

    let snapshot = open(directory.path(), encoder.clone()).await?;
    let database = snapshot.backend();
    wait_embedding_idle(database).await?;
    assert_eq!(
        query(database, statement)?,
        before,
        "durable records restore owner spans"
    );
    query(
        database,
        "USE span_retrieval MATCH (d:Document) SET d.body = 'table only'",
    )?;
    wait_embeddings(database, "span_retrieval", &encoder).await?;
    wait_embedding_idle(database).await?;
    let after = query(database, statement)?;
    assert_eq!(after[0][0]["value"], "table only");
    assert!(
        after[0][1]["value"].as_f64().unwrap_or_default() < 0.1,
        "old spans must disappear after replacement"
    );
    query(
        database,
        "USE span_retrieval MATCH (d:Document) DETACH DELETE d",
    )?;
    wait_embedding_idle(database).await?;
    let rows = query(
        database,
        "USE span_retrieval SEARCH r IN (EMBEDDING INDEX semantic_relationships FOR TEXT 'guitar' USING EXACT LIMIT 10) SCORE AS score RETURN r",
    )?;
    assert!(
        rows.is_empty(),
        "deleted relationship owners cannot leak stale spans"
    );
    database.shutdown_embedding_jobs().await?;
    snapshot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "imports every complete bundled dataset with concurrent reads and live embedding work"]
async fn retrieval_bundled_imports_with_live_embeddings_and_reads() -> Result<()> {
    for dataset in super::super::dataset_loader::DATASETS {
        let directory = tempfile::tempdir()?;
        let encoder = Arc::new(ContentEncoder::new()?);
        let boot = open(directory.path(), encoder.clone()).await?;
        let database = boot.backend().as_ref().clone();
        let importing = database.clone();
        let statement = format!("IMPORT DATASET {}", dataset.name);
        let started = Instant::now();
        let importer = tokio::spawn(async move { query_async(&importing, &statement).await });
        let mut reads = 0_usize;
        loop {
            let pending = !importer.is_finished();
            tokio::time::timeout(
                Duration::from_secs(10),
                query_async(&database, "SHOW PROJECTS"),
            )
            .await
            .map_err(|_| Error::internal("catalog read stalled behind dataset import"))??;
            if pending {
                reads += 1;
            }
            if importer.is_finished() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        importer
            .await
            .map_err(|error| Error::internal(error.to_string()))??;
        assert!(
            reads > 0,
            "a read must finish while import work is scheduled"
        );
        let nodes = query_async(
            &database,
            &format!("USE {} MATCH (n) RETURN count(n)", dataset.name),
        )
        .await?;
        let edges = query_async(
            &database,
            &format!("USE {} MATCH ()-[r]->() RETURN count(r)", dataset.name),
        )
        .await?;
        assert_eq!(nodes[0][0]["value"], dataset.nodes.to_string());
        assert_eq!(edges[0][0]["value"], dataset.relationships.to_string());
        wait_until(|| Ok(!encoder.inputs.lock().is_empty())).await?;
        println!(
            "RETRIEVAL_IMPORT name={} nodes={} relationships={} concurrent_reads={} encoded_windows={} elapsed_ms={}",
            dataset.name,
            dataset.nodes,
            dataset.relationships,
            reads,
            encoder.inputs.lock().len(),
            started.elapsed().as_millis()
        );
        // Qualification concerns write acceptance and live reads with inference enabled. It does
        // not assert that the entire derived backlog has drained before returning control.
        database.shutdown_embedding_jobs().await?;
        boot.runtime().shutdown().await?;
        drop(database);
        drop(boot);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn automatic_semantic_backfills_existing_graph() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    *boot.backend().0.text_embedding.write() = None;
    query(boot.backend(), "CREATE PROJECT existing")?;
    query(
        boot.backend(),
        "USE existing CREATE (a:Person {name:'Ada'}), (b:Task {title:'Plan'}), (b)-[:ASSIGNED_TO {description:'contract'}]->(a)",
    )?;
    assert!(encoder.inputs.lock().is_empty());
    boot.backend().bind_text_embedding(encoder.clone())?;
    wait_embeddings(boot.backend(), "existing", &encoder).await?;
    let hits = query(
        boot.backend(),
        "USE existing SEARCH entity IN (EMBEDDING INDEX graph_semantic FOR TEXT 'contract' LIMIT 10) SCORE AS score RETURN entity, score",
    )?;
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0][0]["type"], "relationship");
    assert_eq!(encoder.inputs.lock().len(), 3);
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
async fn paused_embedding_keeps_graph_queries_responsive_and_fences_endpoint_changes() -> Result<()>
{
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend();
    query_async(database, "CREATE PROJECT paused").await?;
    query_async(
        database,
        "USE paused CREATE (a:Document {body:'contract original'}), (b:Person {name:'Ada'}), (a)-[:ABOUT {description:'contract original relationship'}]->(b)",
    ).await?;
    wait_embeddings(database, "paused", &encoder)
        .await
        .map_err(|e| Error::internal(format!("initial paused fixture: {e}")))?;
    encoder.entered.store(false, Ordering::Release);
    encoder.paused.store(true, Ordering::Release);
    query_async(
        database,
        "USE paused MATCH ()-[r:ABOUT]->() SET r.description = 'guitar obsolete relationship'",
    )
    .await?;
    wait_until(|| Ok(encoder.entered.load(Ordering::Acquire)))
        .await
        .map_err(|e| Error::internal(format!("paused inference admission: {e}")))?;
    let complete_body = format!(
        "{}table latest endpoint",
        "complete source paragraph ".repeat(12_000)
    );
    // There is only one async runtime thread. This timer and canonical read must make progress
    // while the encoder's blocking worker is paused, and another graph write must also complete.
    tokio::time::timeout(Duration::from_millis(250), async {
        tokio::time::sleep(Duration::from_millis(2)).await;
        let rows = query_async(database, "USE paused MATCH (n:Document) RETURN n.body").await?;
        assert_eq!(rows.len(), 1);
        query_async(
            database,
            &format!("USE paused MATCH (n:Document) SET n.body = '{complete_body}'"),
        )
        .await?;
        query_async(
            database,
            "USE paused MATCH ()-[r:ABOUT]->() SET r.description = 'table latest relationship'",
        )
        .await?;
        Result::<()>::Ok(())
    })
    .await
    .map_err(|_| Error::internal("paused embedding blocked graph/runtime progress"))??;
    let project = database.resolve_project_name("paused")?;
    let (live, _) = database.capture_canonical_project(project)?;
    let complete = query_async(database, "USE paused MATCH (n:Document) RETURN n.body").await?;
    assert_eq!(
        complete[0][0]["value"], complete_body,
        "the canonical owner retains complete large source content"
    );
    let edge = live
        .graph
        .edges()
        .next()
        .ok_or_else(|| Error::internal("test relationship absent"))?;
    let (vectors, _) = live
        .indexes
        .vector_search_source(crate::graph::SEMANTIC_RELATIONSHIP_INDEX)
        .ok_or_else(|| Error::internal("test semantic matrix absent"))?;
    let previous = vectors
        .vector_for(edge.id().0)
        .ok_or_else(|| Error::internal("test original vector absent"))?;
    assert!(
        previous[1] > previous[2],
        "paused inference leaves the previously published vector readable"
    );
    encoder.paused.store(false, Ordering::Release);
    wait_embeddings(database, "paused", &encoder)
        .await
        .map_err(|e| {
            Error::internal(format!(
                "latest endpoint completion: {e}; encoder batches: {}",
                encoder.inputs.lock().len()
            ))
        })?;
    let latest = vectors
        .vector_for(edge.id().0)
        .ok_or_else(|| Error::internal("latest relationship vector absent"))?;
    assert!(
        latest[3] > latest[1] && latest[3] > latest[2],
        "only the latest endpoint/relationship content is published"
    );
    assert!(
        encoder
            .inputs
            .lock()
            .iter()
            .all(|text| !text.contains("guitar obsolete")),
        "superseded work is cancelled before completing inference"
    );
    assert!(
        encoder
            .inputs
            .lock()
            .iter()
            .any(|text| text.contains(&complete_body)),
        "encoder receives complete owner text including its trailing content"
    );
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recovery_skips_exactly_the_owners_whose_vectors_are_current() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT skip").await?;
    query_async(
        &database,
        "USE skip CREATE (a:Document {body:'contract original'}), (b:Person {name:'Ada'}), (a)-[:ABOUT {description:'original relationship'}]->(b)",
    )
    .await?;
    wait_embeddings(&database, "skip", &encoder).await?;
    wait_embedding_idle(&database).await?;
    let project = database.resolve_project_name("skip")?;
    let owners = |live: &ProjectState| {
        let mut owners = live
            .graph
            .nodes()
            .map(|node| (crate::types::EntityKind::Node, node.id().0))
            .collect::<Vec<_>>();
        owners.extend(
            live.graph
                .edges()
                .map(|edge| (crate::types::EntityKind::Relationship, edge.id().0)),
        );
        owners
            .into_iter()
            .map(
                |(kind, entity_id)| super::super::embedding_jobs::EmbeddingOwner {
                    project,
                    kind,
                    entity_id,
                },
            )
            .collect::<Vec<_>>()
    };
    let (live, _) = database.capture_canonical_project(project)?;
    for owner in owners(&live) {
        let revision = embedding_owner_dependencies(&live, owner)
            .0
            .unwrap_or(1)
            .max(1);
        assert!(
            embedding_owner_is_current(&live, owner, revision),
            "{owner:?} has a current vector and must be skipped"
        );
    }
    encoder.paused.store(true, Ordering::Release);
    query_async(
        &database,
        "USE skip MATCH (n:Document) SET n.body = 'guitar replacement'",
    )
    .await?;
    let (live, _) = database.capture_canonical_project(project)?;
    let stale = owners(&live)
        .into_iter()
        .filter(|owner| {
            let revision = embedding_owner_dependencies(&live, *owner)
                .0
                .unwrap_or(1)
                .max(1);
            !embedding_owner_is_current(&live, *owner, revision)
        })
        .count();
    assert!(stale >= 1, "a changed owner must not be skipped");
    encoder.paused.store(false, Ordering::Release);
    wait_embeddings(&database, "skip", &encoder).await?;
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_long_explicit_transaction_sees_every_prior_statement_and_commits_them_all() -> Result<()>
{
    let directory = tempfile::tempdir()?;
    let encoder = Arc::new(ContentEncoder::new()?);
    let boot = open(directory.path(), encoder.clone()).await?;
    let database = boot.backend().as_ref().clone();
    query_async(&database, "CREATE PROJECT long_transaction").await?;
    let project = database.resolve_project_name("long_transaction")?;
    let worker = database.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut transaction =
            worker.begin(Some(project), None, CommitAcknowledgement::Published)?;
        let mut run = |statement: String| -> Result<serde_json::Value> {
            let request = serde_json::from_value(serde_json::json!({
                "request_id": Uuid::new_v4(),
                "project_id": project,
                "query": statement,
            }))
            .map_err(|error| Error::internal(error.to_string()))?;
            let mut values = Vec::new();
            transaction.run(request, &mut |event| {
                match event {
                    QueryStreamEvent::Batch { columns, .. } => {
                        for column in columns {
                            values.extend(column.values);
                        }
                    }
                    QueryStreamEvent::Error { code, message, .. } => {
                        return Err(Error::new(code, message));
                    }
                    _ => {}
                }
                Ok(())
            })?;
            serde_json::to_value(values).map_err(|error| Error::internal(error.to_string()))
        };
        for index in 0..300 {
            run(format!("CREATE (:Step {{index: {index}}})"))?;
            if index % 50 == 49 {
                let seen = run("MATCH (s:Step) RETURN count(s)".to_owned())?;
                assert_eq!(
                    seen[0]["value"],
                    (index + 1).to_string(),
                    "statement {index} must see every earlier statement's writes: {seen}"
                );
            }
        }
        transaction.commit()?;
        Ok(())
    })
    .await
    .map_err(|error| Error::internal(error.to_string()))??;
    let rows = query_async(
        &database,
        "USE long_transaction MATCH (s:Step) RETURN count(s), min(s.index), max(s.index)",
    )
    .await?;
    assert_eq!(rows[0][0]["value"], "300");
    assert_eq!(rows[0][1]["value"], "0");
    assert_eq!(rows[0][2]["value"], "299");
    database.shutdown_embedding_jobs().await?;
    boot.runtime().shutdown().await?;
    Ok(())
}
