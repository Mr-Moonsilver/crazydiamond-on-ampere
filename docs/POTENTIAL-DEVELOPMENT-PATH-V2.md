# CrazyDiamond architecture V2
## A portable, research-extensible execution layer for long-context inference

**Status:** proposal for the refactor after a qualified reference exists.  
**Date:** 27 October 2026.  
**Builds on:** `docs/POTENTIAL-DEVELOPMENT-PATH.md`, dated 26 October.  
**Repository basis:** `bcf1b9b94ee8cd2a0f324d54caf477e9471c1fe1`.  
**Scope:** conceptual responsibilities, contracts, scenarios, and migration—not implementation APIs or a commitment to hardware/model support.

This proposal does not change the current E2/E3 experiments, acceptance rules, or priorities. Names below designate responsibilities, not mandatory packages, processes, or class hierarchies. External research supplies design options, not evidence that those options work in this project.

## 1. The decision

**Build an embeddable execution layer, initially integrated with vLLM, around a small common lifecycle and resource contract. Keep model meaning, optimization policy, and execution machinery separately evolvable. Qualify their combinations rather than promising arbitrary interchangeability.**

The purpose is to complete more useful inference work within declared latency, capacity, and correctness requirements. Bounded prefill/decode overlap is the first application. Hierarchical state residency, reusable checkpoints, and alternative execution strategies can subsequently use the same ownership and completion rules.

V1 already identifies execution, engine, model, hardware, and validation boundaries. V2 retains them, but adds three distinctions: active-state residency versus cross-request reuse; optimization decisions versus authority to mutate state; and portable semantics versus the concrete engine/model/hardware execution combination. [R1]

The first release remains narrow. A clean research release of one working configuration should precede a general framework. The refactor must preserve the qualified behavior, not reproduce every experimental queue or prematurely implement every extension described here.

### Architecture choices considered

| Approach | Why not make it the destination? |
|---|---|
| One increasingly configurable vLLM patch bundle | Useful as the first delivery vehicle, but engine assumptions spread into policies and model logic; another engine would duplicate too much. |
| A new universal inference engine | Reimplements serving, allocation, sampling, and kernels before their replacement is justified. Portability becomes a much larger project than the original goal. |
| Independently autonomous research plugins | Each can appear correct alone while competing for memory, scheduling the same work twice, or evicting another component's live state. |
| **Embedded, contract-led modules** | **Recommended:** preserve engine services, share lifecycle authority, and allow replaceable policies and specialized execution implementations within qualified profiles. |

Logical modularity need not create network hops or Python dispatch around every kernel. Resolve most composition at configuration, admission, and safe transitions; keep the performance-critical path compact. External storage may already be a service, but the local executor should not become a collection of microservices.

## 2. A map of responsibilities

The architecture separates four questions: **what the model means; what work is legally allowed; which legal work is preferable; and how that work executes.** Evidence checks the answers without becoming another scheduler.

| Responsibility | Owns conceptually | Must not silently own |
|---|---|---|
| **Engine integration** | Translation to the host engine's requests, scheduler, allocator, workers, sampling, and outputs | A second, inconsistent request or physical-allocation authority |
| **Model semantics** | Required state, valid continuation points, dependencies, and restorable checkpoint boundaries | Hardware partition counts or engine-private batch positions |
| **Lifecycle coordination** | Work identity, reservation, completion, publication, cancellation, and retirement | Attention selection or model arithmetic |
| **Resource coordination** | A consistent budget and admission decision across memory, execution, transfer queues, and communication | A claim that all shared bandwidth can be physically reserved |
| **Execution strategy** | Temporal scheduling, spatial co-execution, or another approved plan | Permission to bypass ownership or numerical requirements |
| **Active-state residency** | Which copies of active state should be close to computation | Which historical tokens the model is allowed to attend to |
| **Prefix and checkpoint reuse** | What completed state is worth retaining, restoring, or recomputing | Inventing a valid checkpoint from an incomplete set of tensors |
| **Transport planning** | Transfer routes, packing, coalescing, prefetch, and outstanding-work limits | Publishing data merely because a transfer was submitted |
| **Execution and storage providers** | Real kernels, graphs, streams, collectives, memory transfers, and durable storage operations | Deciding their own eligibility or declaring themselves qualified |
| **Evidence and qualification** | Conformance tests, placement checks, numerical evidence, resource measurements, and support records | Changing live scheduling or relaxing a failed gate to obtain a result |

These boundaries can share an implementation initially. In particular, lifecycle and resource coordination may remain one small core. Active residency and prefix reuse may use one existing cache manager, but they remain different decisions with different success metrics.

A single authority means coherent decisions, not a central RPC or global barrier for every token. Workers may enforce already-admitted work and credits locally; coordination occurs at the boundaries that require it.

The engine owns public request lifecycle and physical pools where it already does so. The common core owns permission to undertake the extra execution protocol; its decisions become real through the engine adapter. A lease is only effective if the actual allocator honors it. A second bookkeeping table cannot protect memory on its own. The project's current contracts already distinguish delayed publication from allocator protection. [R2]

## 3. The common contract: what must survive every extension

### Identity and authority

A logical request, reusable checkpoint, physical allocation, materialized cache copy, and in-flight operation are distinct identities. Reusing a batch row or memory address does not make its previous contents valid for a new owner. Versioning must distinguish new contents from an old copy at the same location.

Every mutable object has one declared authority. Sharing is permitted under an explicit read-only or exclusive-use rule. The core coordinates permissions, but does not need to replace every engine or storage allocator. For an external cache, its adapter must translate ownership into real provider protections and report completion back.

Reuse also has a trust boundary. Compatible model state is not automatically authorized to cross users or tenants. Checkpoint identity includes the model and effective input/representation identity, layout version, and permitted sharing domain. Persistence carries explicit access, retention, and deletion rules; portability must not make private session state globally reusable.

### Completion and publication

Maintain separate notions of reserved work, executed writes, and committed progress. A host acknowledgement says that a command was received; it does not say that the GPU, copy engine, or peer consumed it.

Source readiness, transfer completion, and final consumption are different dependencies. A temporary source-read lease can end after its last transfer, while request state or destination storage remains owned until later consumers finish. Distributed publication requires the relevant participants and state groups—not just one rank's event.

Publishing a prefix for reuse also differs from making it durable across a crash. The former is an execution-consistency decision; the latter is a storage guarantee. Neither should be inferred from the other. These distinctions extend the existing E3 contract rather than replacing it. [R2]

### Progress and failure

Bound individual submissions **and** accumulated outstanding work. Reserve the resources needed to consume admitted data, so transfers cannot fill every buffer while their consumers wait for resources held elsewhere. Collective participants and submission ordering belong to the execution plan; independently legal local queues do not establish global progress.

Cancellation stops new submissions, then retires already-submitted work at supported boundaries. It is not arbitrary GPU-kernel preemption. A missing completion or failed participant leaves ownership unresolved until recovery proves otherwise. Never free the buffer, switch to an ordinary path, and hope the old operation has stopped.

Fallback is simplest before specialized work is admitted. After partial state mutation, fallback requires a defined drain and a valid committed state, or restart/recomputation. Retry must not publish or apply an update twice.

### One resource accounting model

Account for model assets, active state, optional residency, execution scratch, graph pools, communication buffers, pinned host memory, storage staging, and observation overhead. Distinguish reclaimable capacity from storage currently leased or captured by a graph. Reserve transition peaks, not only steady-state totals. The existing memory ledger demonstrates why these categories matter. [R6]

Policies can request more cache, larger chunks, or another execution route. They cannot each spend the same apparent headroom. Their proposals meet in one admission decision, including host-dispatch capacity and shared-link pressure. Transfer credits control offered load; they are not a hardware bandwidth-isolation guarantee.

The service objective includes both responsiveness and progress: protecting established decoders by indefinitely delaying new prompts is not success. Policies need explicit fairness and starvation limits. Adaptive decisions should operate at declared safe timescales with transition costs accounted for, rather than letting independent controllers repeatedly resize the same resources in response to one another.

## 4. Portability has several axes—not one “backend” switch

### Model family, architecture, and representation

A model adapter should describe a composition of state and computation traits, not a list of hardcoded layer names. Relevant traits include full, sliding-window, or selected-history attention; recurrent and convolution state; expert routing; auxiliary model state; and cross-layer dependencies.

Separate the **semantic model description** from the **execution realization** that binds it to a particular engine, tensor layout, kernel library, and device. Some optimized realizations will remain tightly coupled. Explicit coupling is preferable to hiding it inside an allegedly universal hardware adapter.

An execution realization includes all work and resources it triggers: auxiliary streams, graph pools, library scratch, collectives, and output consumers—not just the visible main kernel. Its lifetime contract must cover those dependencies through teardown. The repository’s capture-owner work demonstrates why logical shutdown and actual safe destruction can differ. [R5]

| Extension | Likely reusable | What needs fresh qualification |
|---|---|---|
| Different weights with the same architecture and shapes | State/continuation contract and much execution machinery | Model identity, numerical behavior, cached-state namespace, and workload performance |
| Different size or configuration in the same family | Family semantics and lifecycle rules | Layouts, parallel partitioning, memory, graph shapes, kernels, and safe operation sizes |
| Different architecture | Ownership protocol, budgets, transport services, and evidence framework | State meanings, checkpoint completeness, pause points, and execution realization |
| Different quantization or state representation | Much scheduling and lifecycle machinery | Numerical contract, kernels, serialization, memory costs, and cache compatibility |

A conventional transformer must not inherit a fake recurrent checkpoint; a recurrent model must not be forced to retain fictitious per-token KV. A mixture-of-experts model is not an entirely separate caching taxonomy: expert routing is an additional execution characteristic that can coexist with different attention/state families.

The checkpoint contract specifies where a consistent snapshot exists, which state must be restored, and which state may instead be reconstructed. Mutable tails are not interchangeable with immutable prefix objects. A newly encountered state type extends that contract; it must not be squeezed into a generic KV page by assumption.

Same architecture never implies that two models can share cached contents. Cross-model or cross-representation reuse requires an explicit, qualified conversion or equivalence—not a shared family label.

### Hardware and topology

The hardware boundary describes actual memory tiers, available execution controls, transfers, events, graphs, collectives, topology, and observation capabilities. CPU placement and host-memory/link sharing matter alongside the GPU model.

Do not encode the current SM split, arena geometry, page size, GPU count, or PCIe arrangement in the portable core. NVIDIA documents architecture-dependent green-context partition constraints and warns that disjoint SM sets do not themselves guarantee concurrent progress. HIP has CU-masked stream mechanisms, but this is not evidence that they reproduce CUDA graph or isolation semantics. [H1–H2]

A port therefore has three obligations: provide a correct ordinary execution realization, implement the required mechanisms, and qualify the complete promised behavior. Different hardware may justify a different strategy. If history fits in device memory, no host-staging path should be imposed merely to resemble the original machine.

### A qualified execution profile

The unit of supported behavior should be a **profile**: a tested combination of engine/version, model/state contract, numerical representation, kernels, hardware/topology, policies, and workload limits.

Separate *detected capability*, *implemented mechanism*, and *qualified behavior*. A profile states whether overlap, graph execution, cold restore, or other features are supported, experimental, or unavailable. Hardware support is not a single yes/no flag; neither is model support.

Qualification is not transitive. Two individually tested modules can fail together. A larger model, different graph path, or additional storage connector may change the valid combination. Offer a declared simpler profile where appropriate; never silently downgrade while preserving the stronger service claim.

## 5. vLLM first, without making vLLM the architecture

The initial integration should reuse vLLM's model loading, request handling, physical cache allocation, sampler, grammar handling, and output machinery wherever possible. Specialized execution hands back valid committed progress through an explicit adapter; it must not fabricate outputs to persuade the scheduler that work finished.

Current vLLM exposes general/model and platform plugin entry points. Its KV connector interface separates scheduler and worker responsibilities and includes asynchronous transfer/lifetime hooks, while remaining experimental. These are useful entry points, not proof of a stable general-purpose API for bounded execution, parked requests, or graph-route transitions. [V1–V3]

Use three integration levels: documented extension points where they fit; a small, source-pinned compatibility layer for missing lifecycle seams; and upstream proposals for those seams once the working implementation establishes their requirements. Version compatibility belongs in the vLLM adapter, not in research policies.

The current upstream HiSparse design already separates normal GPU allocation, source-prefix/residency coordination, and worker-owned bytes and replacement state. Reuse such capabilities where their contracts match rather than creating a competing cache manager. Composing connectors still requires shared ownership and budget checks; registration alone is insufficient. [V4]

Another inference engine should connect through the same conceptual obligations: admit and account for work, expose valid state, submit bounded execution, report completion, and accept committed progress. Its integration may initially support storage or telemetry without supporting co-execution. An HTTP-compatible frontend is not an execution adapter.

**Keep one authoritative admission decision and one authoritative release decision for each resource.** The host engine and this layer may contribute different policy information, but they must not independently schedule, free, or publish the same work.

## 6. Research domains become extension seams

Use problem domains as names. Papers are implementations or evidence within those domains, not mandatory packages. A single paper may contribute to several domains, and one implementation may fuse several responsibilities for efficiency.

| Domain / architectural question | Relevant research or project | Reusable idea and boundary |
|---|---|---|
| **Phase scheduling:** when and how should prefill and decode share execution? | Nexus, DuetServe, BulletServe [P1–P3] | Cost-aware resource choices and controlled switching. The policy proposes an approved execution plan; it cannot invent memory or isolation. |
| **Operation scheduling:** which complementary operations can progress together? | NanoFlow [P4] | Finer-grained compute/memory/communication overlap. Requires model-valid continuation points and a progress-safe plan. |
| **Kernel co-execution:** can work be combined inside a kernel? | POD-Attention [P5] | A fused realization may outperform separate kernels. It is a distinct plan, not a universally compatible switch added to disjoint lanes. |
| **Active-state residency:** which selected history should remain on device? | HiSparse, SPIN, UlaCache [P6–P8] | Separate logical selections from physical placement; optimize shared or per-request cache budgets. Preserve the model's declared selection semantics. |
| **Elastic residency and speculation:** what can occupy spare memory? | Adaptive DHiSparse [P9] | Separate required working state from reclaimable residency; share suitable retrieval work. Speculative state still needs its own acceptance/rollback contract. |
| **I/O admission and transfer planning:** when are irregular recalls worthwhile? | PulseInfer [P10] | Schedule and coalesce transfers based on I/O costs. Its selection-changing ideas are not automatically exact transport optimizations. |
| **Checkpoint economics:** which completed states avoid the most recomputation? | Marconi; Sparse Prefix Caching for Hybrid and Recurrent LLM Serving [P11–P12] | Reuse-aware admission/eviction and checkpoint placement. A hybrid hit must restore a consistent set of model states. |
| **Persistent state:** how can reusable work outlive warm memory? | LMCache [P13] | Storage tiers, asynchronous persistence/restore, and provider integration. Start with inactive state; do not turn active decode misses into unbounded disk waits. |
| **Placement across devices:** when should phases use separate hardware? | DistServe [P14] | Separate-device placement and goodput objectives. Requires a qualified handoff protocol and resource accounting, not only a new scheduler. |
| **Fine-grained accelerator control:** how can execution be right-sized? | LithOS [P15] | Resource-control ideas inform the hardware/execution boundary. They do not require turning this project into a general GPU operating system. |
| **Numerical behavior and reproducibility** | DeepInfer [P16]; the project's correctness protocol [R3] | Numerical mode and batch behavior must be explicit, separate from byte transport and placement. A deterministic mode is a separately qualified choice. |

Here SPIN means the hierarchical-memory paper `2604.26837`, not another work sharing that acronym. Research baselines, model assumptions, and hardware differ; their reported speedups are not budgets or predictions for this project.

An extension should declare the decision it changes, state it reads/writes, prerequisites, resource costs, numerical effect, incompatibilities, and evidence needed. Classify its change as state-preserving transport, a different numerical realization, or a changed model algorithm/representation. These classes require different tests; no performance module may quietly move between them.

**Policies must compose through contracts, not optimism.** For example, more optional GPU residency consumes memory that a new split-graph bank also needs. The residency and execution policies submit a joint feasible proposal, or one loses its request. If a fusion requires inseparable changes across several domains, package a named combined realization and qualify it as such rather than forcing a misleading one-module abstraction.

## 7. Follow one request through the architecture

A long prompt arrives while established requests decode. The engine adapter supplies its validated request identity, model configuration, current progress, and resource commitments. The model description identifies required state and legal continuation boundaries.

The reuse policy determines whether a complete compatible checkpoint can replace some computation. Residency and transport policies estimate the remaining movement. The execution policy proposes a supported ordinary, spatial, or other approved route. Resource coordination evaluates them together, including transition overhead, scratch, and existing obligations. The engine makes admission effective; a parked request still consumes the appropriate capacity.

Execution then advances in bounded units. A provider prepares dependencies and issues actual work. The lifecycle coordinator accepts completion only under the selected provider's qualified semantics. Decode continues through its approved route; a pending prefill transfer must not monopolize the host dispatcher or silently use an unqualified bulk-read path.

When the required state and inter-worker consumers are complete, progress is committed through the engine adapter. The engine retains sampling and public output semantics. A completed checkpoint may then become a reuse candidate; persisting it is a separate operation. Later cancellation, eviction, or route transitions use the same ownership rules.

This path is the compositional test: a capability has a clear role in it, a defined authority boundary, and observable completion. A component that cannot explain those relationships is not ready to become a portable module.

## 8. Scenarios that test the boundaries

These are design exercises, not claims of existing support.

### A. Another model in the same family

A larger checkpoint retains the same mix of state types but changes layer counts and head dimensions. Reuse family semantics, not the old page geometry or graph inventory. Instantiate a new execution profile, discover memory/topology, and qualify the new kernels and continuation bounds. Existing checkpoint contents remain namespaced to the old model.

**Architecture test:** this should not require editing lifecycle rules, but may require new execution specializations. A different mixture or state-update rule is not merely a size change.

### B. A conventional transformer on a larger GPU

The model has no recurrent checkpoint and its active history fits in device memory. Select a resident profile; omit host-history movement while retaining state identity, scheduling, cancellation, and evidence. Prefix reuse uses the model's valid KV boundaries. Fusion or spatial sharing is chosen from supported realizations, not imposed by the old offload design.

**Architecture test:** removal of an unnecessary memory tier should simplify the selected plan, not require a fake host pool or rewrite of the core.

### C. AMD or a different NVIDIA topology

The target may have different graph support, kernels, partition controls, peer links, and host-transfer behavior. Reuse semantic and lifecycle contracts. Replace and qualify the execution/hardware implementation and recalibrate policies. CU masks, stream priorities, and physical compute partitions must not be represented as interchangeable promises. [H1–H2]

**Architecture test:** the system can state which behavior remains supported and which evidence is missing. It does not claim isolation because a similarly named API returned successfully. Mixed-vendor tensor parallelism is a separate, much larger profile—not an automatic consequence of two device backends.

### D. A second inference engine

The new engine may use different batching, cache allocation, and output ownership. Its adapter translates actual lifecycle commitments; model semantic descriptions remain reusable, but tensor bindings and graph integration may change. Existing engine features should supply capabilities where possible rather than being bypassed.

**Architecture test:** the second engine does not require a fork of the lifecycle protocol. If it cannot expose safe bounded execution, storage-only integration may still be useful, explicitly without a co-execution claim.

### E. An agent returns after its checkpoint moved to SSD

The reuse policy compares restore cost with recomputation. A storage provider retrieves a versioned checkpoint manifest; model semantics establish which history, recurrent state, and other objects must agree at one frontier. Reserve restore workspace before loading. Publish availability only when the required set is valid. A missing or corrupt object becomes a cache miss, not partially restored inference.

**Architecture test:** active decode does not inherit arbitrary disk latency. Storage transfers compete within a declared I/O budget; their providers cannot evict leased sources or duplicate large warm pools unnoticed. Cross-engine checkpoint exchange needs a qualified layout/conversion contract. LMCache's model-specific restrictions illustrate why storage availability alone is insufficient. [P13]

### F. Adaptive partitioning meets a fused-attention implementation

A partition policy proposes separate compute regions while a fused attention kernel expects both phases within one execution region. These are alternative plans at that boundary, not automatically additive optimizations. Choose a compatible realization, or compose them only where explicit operation-level ownership permits it. Account for changed graph/scratch requirements and transition cost.

**Architecture test:** compatibility is checked before admission. A collection of individually successful optimizations cannot silently redefine each other's resource assumptions. Start with a few qualified routes rather than an unrestricted optimizer.

### G. Cancellation during DMA and pipeline handoff

A request is canceled after data movement begins, with a peer still consuming a previous activation. Stop new work; retain affected source, arena, and peer-buffer ownership until their respective consumers finish. Delayed receipts are tied to the old request generation and cannot release a new owner's storage. A failed peer triggers recovery, not an invented successful drain.

**Architecture test:** no policy or cache provider can override the lifecycle response. Returning to ordinary execution is allowed only from a valid recovery boundary.

### H. Speculation, multimodality, or approximate caching is added later

Speculative decoding introduces provisional state, verification, and accepted versus rejected progress. A remote encoder introduces additional input identity and handoff dependencies. Lossy KV compression introduces a new numerical representation. None is simply another cache setting.

**Architecture test:** the extension supplies its missing semantic contract and profile tests. Speculation can preserve a target sampling distribution when implemented correctly, but still changes commit/rollback requirements. Approximation must be separately authorized; it cannot hide inside a supposedly exact transport provider.

## 9. Evidence is a first-class boundary, not the hot path

Retain three different forms of observation. **Runtime safety checks** enforce ownership and supported routes. **Lightweight policy telemetry** measures demand and service without blocking dispatch. **Qualification instrumentation** performs expensive byte comparisons, native-placement tracing, and numerical diagnosis in bounded test windows.

They may share identifiers but not interchangeable conclusions. CPU contract tests do not establish native completion; a static graph inventory does not prove executed placement; forced token equality does not establish probability equality; a clean idle snapshot does not establish that subsequent work drained. The repository's graph and correctness protocols are useful foundations. [R3–R5]

Qualify a profile across four dimensions: state/lifetime correctness, numerical behavior, resource behavior, and useful service under matched load. Test the real asynchronous path as well as synchronized oracles: extra waits can hide a race. Include cancellation, page reuse, partial failures, unsupported shapes, and transitions.

Keep byte-preserving transport checks separate from floating-point execution checks and algorithmic quality evaluation. Changing bucket reductions or kernels can change numerics even when selected data is unchanged. The acceptance rule belongs to the declared profile and experiment, not to the candidate being judged. [R2–R3]

Performance reports should include valid completed work, first-token latency, individual decode gaps, prefill progress, capacity, and resource peaks. Compare the same workload and service requirements, with full-resource and matched-partition controls where relevant. Label reduced quality, capacity, or hardware resources explicitly. Diagnostic traces are not the performance denominator. DistServe's goodput framing is a useful reference, not a promise of hard real-time guarantees. [P14]

Validation machinery must itself have coverage, capacity, and overhead records. Missing or dropped evidence cannot pass. Expensive observers remain optional at runtime; essential ownership checks do not. Freeze evidence for each release profile so an upstream library upgrade cannot quietly inherit old qualification.

## 10. Migration after ground truth

**First, freeze the reference.** Preserve one reproducible configuration, effective settings, model/representation identity, source and native-library versions, topology, workloads, and acceptance rules. “Ground truth” means this bounded reference—not universal correctness or the completion of every planned optimization.

**Second, extract contracts without changing execution.** Map existing invariants to the responsibilities above. Separate machine-specific queues and operational records from the distributable runtime, retaining the historical evidence. Keep the original runnable reference while restructuring.

**Third, contain engine and model assumptions.** Put vLLM-version seams behind the adapter; extract the current model's state/continuation description; retain the existing kernels and transport path. Reconcile real allocator ownership before calling the boundary portable. Do not change scheduler policy, precision, and transport while evaluating this step.

**Fourth, extract one policy at a time.** Start with the current fixed policy as the reference implementation. Make it replaceable without changing its decisions. Test active residency, prefix reuse, and transfer planning independently, then their combinations. Compare memory, host overhead, and latency after each extraction; reject abstraction overhead that defeats the service objective.

**Fifth, test the abstraction on deliberately different extensions.** Validate another configuration in the same model family, then a different architecture. On another development track, validate another NVIDIA configuration. Prepare a thin second-engine feasibility adapter early enough to expose vLLM leakage, without committing to full support. Choose the next full port based on which architectural assumption needs testing, not a promise to support every combination.

**Sixth, expand the qualified catalogue.** Add adaptive policies, cold storage, or a different accelerator backend as separate experiments. Compose grouping, quantization, speculation, and other features only through new or extended profiles. A module can be reusable before every proposed deployment is supported.

Release the narrow research package once reproducible; do not hold it hostage to all six stages. Hardware ports and broad model support follow evidence. Preserve a rollback path at every migration boundary; this is incremental replacement, not a rewrite followed by one final benchmark.

## 11. Documentation should answer decisions, not narrate implementation

Keep a small permanent documentation set. This overview explains responsibilities and tradeoffs. A short **component card** states each boundary's purpose, authority, inputs/outputs in conceptual terms, invariants, dependencies, and unsupported combinations. A **profile card** records effective behavior, versions, resource budgets, evidence, and limits. Brief **decision records** explain consequential choices and rejected alternatives.

Keep detailed experiment logs, source-pin inventories, and run-specific operating instructions in a referenced evidence archive. They remain authoritative for their runs, but must not become the architectural introduction. Current implementation status should be generated or maintained in one location, with links from historical documents rather than competing “current” sections.

A research contribution should name the domain it changes and include its hypothesis, compatibility requirements, resource/quality effects, and matched evaluation. Prefer a new policy or provider over a new global flag. When a change spans boundaries, document the combined realization rather than concealing the coupling.

Before public distribution, choose a license, preserve third-party notices, review redistribution rights, and exclude secrets, private payloads, weights, and operational identifiers. Keep private laboratory history intact rather than deleting evidence to make the release look tidy.

## 12. Decisions to leave open until the reference is established

Do not freeze final APIs, package boundaries, a universal graph representation, cache replacement policy, or an adaptive control algorithm now. The first extraction should reveal which contracts are genuinely stable.

Keep four decisions visible: the minimum engine hooks needed upstream; which state types can be serialized portably; what placement/progress evidence each hardware backend can provide; and which extension most usefully tests the design after the first profile. Their answers determine implementation priorities, not the other way around.

**Success for V2:** a new hardware provider, model family, engine adapter, or research policy can be added by changing the relevant boundary and qualifying a declared composition—without copying the whole engine, weakening existing ownership rules, or pretending that support transfers automatically.

---

## Sources and design basis

Repository references are pinned to the reviewed snapshot. External sources were checked on 27 October 2026; project documentation can evolve. Research mappings above are proposed architectural interpretations, not claims that those projects implement this architecture or that their published results transfer to the current hardware.

### Repository foundations

**R1.** [Potential development path](docs/POTENTIAL-DEVELOPMENT-PATH.md) — V1 and the conditional, reference-preserving refactor.

**R2.** [E3 contract decisions](docs/e3-briefs/contract-decisions.md) — ownership, bounded work, publication, and engine integration.

**R3.** [E3 correctness protocol V2](docs/E3-CORRECTNESS-PROTOCOL-V2.md) — separate transport, numerical, placement, and service evidence.

**R4.** [Graph-routing brief](docs/e3-briefs/graph-routing.md) — route, storage, graph-pool, and consumer ownership.

**R5.** [Allocator-safe capture-owner lifetime](docs/VM-dev-JOB7B.md) — logical shutdown versus actual native-object lifetime.

**R6.** [Memory ledger](docs/MEMORY-LEDGER.md) — named resource consumers, measured versus estimated capacity.

### Engine, storage, and hardware boundaries

**V1.** [vLLM plugin system](https://docs.vllm.ai/en/latest/design/plugin_system/) — plugin entry points and version-compatibility responsibilities.

**V2.** [vLLM model registration](https://docs.vllm.ai/en/latest/contributing/model/registration/) — out-of-tree model integration.

**V3.** [vLLM KV connector base](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) — scheduler/worker roles, asynchronous lifetime hooks; experimental interface.

**V4.** [vLLM HiSparse local offload architecture](https://docs.vllm.ai/en/latest/design/hisparse/) — separation of allocator, logical identity/residency, and worker bytes; experimental design.

**H1.** [CUDA 13.0 green contexts](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html) — architecture-dependent partitions and progress limitations.

**H2.** [ROCm HIP stream implementation](https://github.com/ROCm/clr/blob/develop/hipamd/src/hip_stream.cpp) — CU-masked stream mechanism; not evidence of equivalent CUDA behavior.

### Research and implementation references

**P1.** [Nexus](https://arxiv.org/abs/2507.06608) — intra-GPU phase allocation, cost modeling, and switching stability.

**P2.** [DuetServe](https://arxiv.org/abs/2511.04791) — adaptive GPU multiplexing and interruption-free dispatch; revised May 2026.

**P3.** [BulletServe](https://github.com/zejia-lin/BulletServe) — spatial/temporal orchestration implementation.

**P4.** [NanoFlow](https://github.com/efeslab/Nanoflow) — operation-level compute, memory, and communication overlap.

**P5.** [POD-Attention](https://arxiv.org/abs/2410.18038) — prefill/decode attention co-execution within a kernel.

**P6.** [HiSparse](https://arxiv.org/abs/2608.07009) — hierarchical sparse-attention KV residency and exact retrieval.

**P7.** [SPIN: Unifying Sparse Attention with Hierarchical Memory](https://arxiv.org/abs/2604.26837) — separate algorithm-defined selection from placement/retrieval and unify access granularity.

**P8.** [UlaCache](https://arxiv.org/abs/2610.29820) — logical addressing independent of placement; shared GPU caching.

**P9.** [Adaptive DHiSparse](https://arxiv.org/abs/2610.13708) — load-adaptive residency and speculative-decoding integration.

**P10.** [PulseInfer](https://arxiv.org/abs/2609.34555) — I/O-aware recall scheduling and coalescing; some techniques also change selection.

**P11.** [Marconi](https://arxiv.org/abs/2411.19379) — hybrid-prefix admission/eviction based on reuse and saved computation.

**P12.** [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219) — exact checkpoint placement and suffix recomputation.

**P13.** [LMCache architecture](https://docs.lmcache.ai/mp/architecture.html) and [Flash-Next recipe](https://docs.lmcache.ai/recipes/qwen3_8_flash_next.html) — storage providers, asynchronous state movement, and model/layout-specific limitations.

**P14.** [DistServe](https://arxiv.org/abs/2401.09670) — physical phase disaggregation and goodput under latency constraints.

**P15.** [LithOS](https://arxiv.org/abs/2504.15465) — fine-grained accelerator scheduling and right-sizing.

**P16.** [DeepInfer](https://github.com/deepseek-ai/DeepInfer) — explicit batch-invariant and deterministic operating modes; not a drop-in implementation for this deployment.
