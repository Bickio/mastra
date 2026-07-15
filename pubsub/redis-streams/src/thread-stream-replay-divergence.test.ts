/**
 * Repro: `subscribeToThread` returns a DIFFERENT replay backlog depending on
 * which server instance handles the subscribe, when RedisStreamsPubSub is the
 * shared pubsub for two or more server processes.
 *
 * Two interacting code sites:
 *
 * 1. `RedisStreamsPubSub.subscribe()` without `options.group` creates a fresh
 *    private `__fanout-<uuid>` consumer group anchored at stream id '0'
 *    (`xGroupCreate(streamKey, group, '0', { MKSTREAM: true })` in
 *    pubsub/redis-streams/src/index.ts), so every fresh subscriber replays the
 *    topic's full retained history. That is documented fan-out behavior.
 *
 * 2. `AgentThreadStreamRuntime` (packages/core/src/agent/thread-stream-runtime.ts)
 *    stamps every `stream-part` it publishes with a per-runtime-instance
 *    `sourceId` (`#getSourceId`), and its `subscribeToThread` handler drops
 *    incoming parts where `data.sourceId === this.#id`. The self-suppression is
 *    correct for LIVE runs — a local record in `threadRunsByStreamId` serves
 *    buffered parts to local subscribers instead — but once a run COMPLETES,
 *    `#watchThreadRunCompletion` deletes that record. On replay, the origin
 *    instance therefore rebuilds its own past runs via `createRemoteRun` and
 *    then discards every one of their `stream-part`s: the run replays as an
 *    empty shell. A different instance (different `#id`) replays the same run
 *    in full. (`run-registered` / `run-completed` carry no sourceId and replay
 *    everywhere.)
 *
 * Net effect with >= 2 server processes behind a load balancer: the same
 * `subscribeToThread` call yields the run's full history or an empty history
 * depending on which process the request lands on. Corollary: runs that never
 * persisted (mid-stream model errors, aborts) re-stream their partial content
 * to every fresh subscriber served by a non-origin process.
 *
 * Why existing tests never see this: the in-memory EventEmitterPubSub has no
 * replay at all, and a single process suppresses ALL of its own history.
 *
 * THIS TEST FAILS ON MAIN BY DESIGN — it asserts the correct invariant, that a
 * fresh subscribe yields an equivalent backlog on either instance.
 *
 * Topology: two AgentThreadStreamRuntime instances in ONE test process, each
 * bound to its own RedisStreamsPubSub pointed at the same Redis. The runtime
 * class is directly instantiable (the Agent-facing module singleton is just
 * `export const agentThreadStreamRuntime = new AgentThreadStreamRuntime()`),
 * and the per-instance `#id` is the only thing that distinguishes processes
 * here — so two in-process instances are the minimal stand-in for two servers.
 * The same package's agent-thread-cross-process.test.ts fixtures construct the
 * runtime the same way.
 *
 * Run: docker compose up -d --wait && pnpm vitest run src/thread-stream-replay-divergence.test.ts
 */
import { randomUUID } from 'node:crypto';
import type { Agent } from '@mastra/core/agent';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

// Not part of the public surface yet; reach into core source directly, exactly
// like test-fixtures/agent-thread-worker.entry.ts does.
import { AgentThreadStreamRuntime } from '../../../packages/core/src/agent/thread-stream-runtime';

import { flushRedis, REDIS_URL } from '../test-fixtures/harness';
import { RedisStreamsPubSub } from './index';

type ThreadSubscription = Awaited<ReturnType<AgentThreadStreamRuntime['subscribeToThread']>>;

const TEXTS = ['Hello', ' from', ' the completed run'];

/**
 * Minimal stand-in for a finished MastraModelOutput: a fullStream of parts the
 * broadcast tee will pump + publish, and a manually resolved _waitUntilFinished
 * so the test controls exactly when `run-completed` is published.
 */
function makeFakeRunOutput(runId: string) {
  let finishRun!: () => void;
  const finished = new Promise<void>(resolve => (finishRun = resolve));
  const parts = [
    { type: 'start', runId, payload: {} },
    ...TEXTS.map((text, i) => ({ type: 'text-delta', runId, payload: { id: `text-${i}`, text } })),
    {
      type: 'finish',
      runId,
      payload: { stepResult: { reason: 'stop' }, usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0 } },
    },
  ];
  const output: any = {
    runId,
    status: 'running',
    fullStream: new ReadableStream({
      start(controller) {
        for (const part of parts) controller.enqueue(part);
        controller.close();
      },
    }),
    _waitUntilFinished: () => finished,
  };
  return { output, finishRun };
}

/**
 * Drain a subscription's stream until no part arrives for `quietMs`, then
 * unsubscribe. Replay from Redis arrives in one quick burst, so a short quiet
 * window collects the entire backlog a fresh subscriber is served.
 */
async function collectBacklog(sub: ThreadSubscription, quietMs = 1500): Promise<any[]> {
  const collected: any[] = [];
  const iter = sub.stream as AsyncGenerator<any>;
  while (true) {
    const next = iter.next();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const winner = await Promise.race([
      next.then(result => ({ quiet: false as const, result })),
      new Promise<{ quiet: true }>(resolve => {
        timer = setTimeout(() => resolve({ quiet: true }), quietMs);
      }),
    ]);
    clearTimeout(timer);
    if (winner.quiet) {
      sub.unsubscribe();
      await next.catch(() => {});
      return collected;
    }
    if (winner.result.done) return collected;
    collected.push(winner.result.value);
  }
}

async function waitFor(predicate: () => boolean, timeoutMs = 10_000, what = 'condition'): Promise<void> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (predicate()) return;
    await new Promise(r => setTimeout(r, 50));
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for ${what}`);
}

const textOf = (parts: any[]) => parts.filter(p => p?.type === 'text-delta').map(p => p.payload?.text);
const shapeOf = (parts: any[]) => parts.map(p => p?.type);

describe('subscribeToThread replay divergence across runtime instances (RedisStreamsPubSub)', () => {
  // "Process A" and "Process B": two runtime instances (distinct #id), one shared Redis.
  const pubsubA = new RedisStreamsPubSub({ url: REDIS_URL });
  const pubsubB = new RedisStreamsPubSub({ url: REDIS_URL });
  const runtimeA = new AgentThreadStreamRuntime();
  const runtimeB = new AgentThreadStreamRuntime();
  const agent: any = { id: 'repro-agent', name: 'Repro Agent' };

  beforeAll(async () => {
    // Fails fast (instead of hanging) when Redis isn't up.
    await flushRedis(REDIS_URL);
  });

  afterAll(async () => {
    await Promise.allSettled([pubsubA.close(), pubsubB.close()]);
    await flushRedis(REDIS_URL).catch(() => {});
  });

  it('a fresh subscribe yields the same backlog on the origin instance as on any other instance', async () => {
    const resourceId = `replay-divergence-${Date.now()}`;
    const threadId = `thread-${randomUUID()}`;
    const target = { resourceId, threadId };
    const runId = randomUUID();

    // Live subscriber on B: baseline + a deterministic gate that every publish
    // from A's run has landed in Redis before the replay phase starts.
    const liveSub = await runtimeB.subscribeToThread(agent as Agent<any, any, any, any>, target, pubsubB);
    const liveParts: any[] = [];
    const livePump = (async () => {
      for await (const part of liveSub.stream as AsyncGenerator<any>) {
        liveParts.push(part);
      }
    })();

    // Run a turn to completion on instance A. registerRun broadcasts
    // run-registered + every stream part (stamped with A's sourceId), and once
    // _waitUntilFinished resolves, #watchThreadRunCompletion deletes A's local
    // run record and publishes run-completed.
    const { output, finishRun } = makeFakeRunOutput(runId);
    await runtimeA.registerRun(
      agent as Agent<any, any, any, any>,
      output,
      { runId, memory: { resource: resourceId, thread: threadId } } as any,
      pubsubA,
    );

    await waitFor(() => liveParts.some(p => p?.type === 'finish'), 10_000, 'live subscriber to see the finish part');
    expect(textOf(liveParts)).toEqual(TEXTS); // live cross-instance delivery works

    finishRun();
    // run-completed observed by B => it is in the Redis stream, in order.
    await waitFor(() => liveSub.activeRunId() === null, 10_000, 'run-completed to reach the live subscriber');
    liveSub.unsubscribe();
    await livePump;

    // The moment under test: a client reconnects after the run completed and
    // its subscribe is served by instance A (the origin) or instance B.
    const freshOnA = await runtimeA.subscribeToThread(agent as Agent<any, any, any, any>, target, pubsubA);
    const freshOnB = await runtimeB.subscribeToThread(agent as Agent<any, any, any, any>, target, pubsubB);
    const [replayA, replayB] = await Promise.all([collectBacklog(freshOnA), collectBacklog(freshOnB)]);

    // Wiring guard: the non-origin instance replays the completed run in full
    // (fan-out groups anchor at '0', so the backlog is retained and served).
    expect(textOf(replayB), 'non-origin instance should replay the completed run').toEqual(TEXTS);

    // THE INVARIANT (fails on main): the origin instance must serve the same
    // backlog. On main it drops every replayed part of its own past runs
    // (sourceId self-suppression + completed-run record already deleted), so
    // the run replays as an empty shell: expected [] to equal the full run.
    expect(shapeOf(replayA), 'origin instance must replay the same parts as the non-origin instance').toEqual(
      shapeOf(replayB),
    );
    expect(textOf(replayA)).toEqual(textOf(replayB));
  }, 40_000);
});
