# IronGraph for Rust

**Embeddable Cypher graph database with sub-µs point reads, built-in streams, queues, and local text embeddings. Rust SDK.**

Use Cypher to query graph structure, search text and vectors, inspect property history, and
administer the database. Built-in Kafka-compatible Streams and AMQP-compatible Queues handle event
and message workloads. `irongraph-sdk` provides native embedded access and remote Query API/Bolt
clients for Rust. IronGraph is open-source software released under the Apache License 2.0.

## Install

You need Rust 1.99.1 or later, a native linker, and an official release. Native release targets
are macOS 15+ ARM64, Linux with glibc 2.28+ on ARM64 or AMD64, iOS 18+ ARM64
(device and Apple Silicon simulator), and Android 12+ ARM64. Phone targets provide the
native library for this Rust SDK; Python, Node.js, and standalone packages target desktop hosts.
These are package build baselines; check your release's qualification results before deploying.
Cross-built phone libraries do not imply device runtime qualification. Once the matching SDK
and native artifacts are available from the official distribution channel:

```sh
cargo add irongraph-sdk
```

The SDK automatically downloads a version-specific native archive and verifies its checksum.
Allow network access during the first build. Your application compiles the Rust interface and
links the precompiled database; the database implementation is supplied only as a binary.

For iOS, install Xcode with iOS platform support and select either `aarch64-apple-ios`
or `aarch64-apple-ios-sim`. Set `IPHONEOS_DEPLOYMENT_TARGET=18.0` or later when
building your application. For Android, install NDK `29.0.14206865`, select
`aarch64-linux-android`, and configure your linker for API level 31 or later.
Install the matching Rust target with `rustup target add <target>` before building.
Each release supplies a target-specific static library, third-party notices, and a
`native-manifest.json` containing the library's download URL and SHA-256 checksum.

For disconnected builds, obtain the official native archive for your exact SDK version and
target while online. Verify it against the release checksums, then copy it into an absolute
directory with the filename `libirongraph_ffi.a`. Set `IRONGRAPH_NATIVE_DIR` to that directory
before building. Cargo dependencies must also be cached or vendored before using `cargo --offline`.
The automatic download cache alone does not support every fresh offline build. Offline database
startup additionally requires the embedding model to be installed before disconnecting.

## Store and read a text document

Use a writable directory exclusively owned by your application process. Default startup
downloads the local embedding model if absent, then loads and warms it. Allow
network access and sufficient disk space on first use.

```rust
use irongraph_sdk::{EmbeddedDatabase, EmbeddedOptions, ExecutionDevice, Query};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let database = EmbeddedDatabase::open(
        EmbeddedOptions::new("./irongraph-data").with_execution_device(ExecutionDevice::Cpu),
    )?;
    database.query(Query::new("CREATE PROJECT IF NOT EXISTS notes"))?;
    let result = database.query(Query::new(
        "USE notes
         MERGE (document:Document {id: 'welcome'})
         SET document.body = 'Graphs connect facts.'
         RETURN document.body AS body",
    ))?;
    println!("{}", result.rows[0][0]["value"].as_str().unwrap());
    database.close()?;
    Ok(())
}
```

Expected output: `Graphs connect facts.` The text document persists; running the example again
updates the same text document. Use `Query::with_parameter` for application-supplied values.
Next, declare an embedding index on the text property and use `MATCH … SEARCH … RETURN`
to combine retrieval with graph filters.

The example selects CPU across native release targets and keeps automatic text embedding
enabled. Select `EmbeddingDevice::Metal(0)` with `with_embedding_device` on a supported Mac
to accelerate text inference.

## Use an async application

Use the async methods inside a Tokio runtime so database work leaves the application's runtime
threads free. Every call uses the same embedded database and shared graph.

Add Tokio with its `macros` and `rt-multi-thread` features to your application.

```rust
use irongraph_sdk::{EmbeddedDatabase, EmbeddedOptions, Query};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let database = EmbeddedDatabase::open_async(EmbeddedOptions::new("./irongraph-data")).await?;
    database.query_async(Query::new("CREATE PROJECT IF NOT EXISTS notes")).await?;
    let result = database.query_async(Query::new("USE notes MATCH (n) RETURN count(n)")).await?;
    println!("{} rows", result.rows.len());
    database.close_async().await?;
    Ok(())
}
```

Expected output: `1 rows`. Async variants also cover streaming, status, cancellation,
flushing. Await `close_async` during orderly shutdown. Concurrent data calls have
asynchronous worker scheduling without a configurable operation quota.

## Use the database capabilities

The same `query` method supports text document updates, indexes, temporal data, graph algorithms,
and topic, queue, exchange, and binding administration. Text documents are ordinary graph nodes;
their complete text persists through the same transactions, asynchronous persistence and recovery as other data.

Select projects explicitly with `USE` or `Query::with_project`; there is no implicit default.
Each project has `OBSERVED`, `KNOWLEDGE`, and `WORKSPACE` layers for source facts, curated facts,
and working data. Query results retain typed values, including vectors and temporal values.

One embedded instance owns its directory. Graph execution uses one shared CPU graph; text inference
selects its device independently. CUDA text inference requires a CUDA-enabled release. Parallel reads
do not wait for writers and may observe mixed values during a multi-record write. Keep the database
open for the application's lifetime and call `close` during orderly shutdown. IronGraph
embeds text locally and does not run generative language models.

Use `RemoteClient::api_mtls` or `RemoteClient::bolt_mtls` with `MutualTls` for remote access.
Remote connections require mutual TLS and project authorization. Plain connections are
loopback-only.

## Database capabilities

| Capability | What you can do |
| --- | --- |
| **Graph queries and analytics** | Match relationships and paths with Cypher; run shortest paths, PageRank, connected components, and community detection. |
| **Temporal properties and analysis** | Retain property history, read values with `AT TIME`, inspect samples with `HISTORY`, and aggregate with time windows and maintained rollups. |
| **Text documents and search** | Store the full text of articles, notes, manuals, and other written content on graph nodes; search that text with text and vector indexes and automatic local embeddings. |
| **Built-in Kafka-compatible Streams** | Produce and consume events through supported Kafka clients; manage topics, partitions, retention, and consumer-lag monitoring. |
| **Built-in AMQP-compatible Queues** | Use classic and stream queues, direct/fanout/topic exchanges, bindings, and retention with supported AMQP clients. |

Cypher handles graph operations, temporal analysis, search, and stream/queue administration.
Message producers and consumers use the supported Kafka or AMQP protocols through the instance's
configured listeners. The SDK query interface does not replace those protocol clients.

Explicit projects and the `OBSERVED`, `KNOWLEDGE`, and `WORKSPACE` layers organize data.
Indexes and unique constraints, transactions, asynchronous persistence and recovery are part of the database.

The standalone instance serves its web console at
[http://127.0.0.1:18484/web/](http://127.0.0.1:18484/web/) by default and also supports local MCP
access. Start the official standalone distribution before opening that address. Opening an
embedded database through Python, Node.js, or Rust does not start a web server or expose the
console. For a configured remote instance, use its HTTPS address followed by `/web/`, with
the required browser-managed client certificate.

Temporal reads apply to declared properties within their retention window. Graph topology and
ordinary properties are read in their current state.

## License

IronGraph is licensed under the Apache License 2.0. Third-party components and the embedding model
retain their own terms.
