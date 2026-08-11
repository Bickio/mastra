/**
 * Repro: a run that FAILS mid-stream never persists its assistant message
 * (Mastra flushes messages at run end), but its partial chunks were already
 * published to the retained thread-stream topic. A later fresh
 * `subscribeToThread` — served by a non-origin runtime instance — replays that
 * content in full: "phantom" partial assistant messages that message history
 * can never reconcile, because the messageId was never persisted.
 *
 * Wire signature of the failed run on the topic: `start` + text-deltas + an
 * `error` stream-part (any trailing `finish` carries stepResult.reason
 * 'error') — and the topic still receives the `run-completed` control event,
 * so nothing distinguishes it from a durable run at replay time.
 *
 * #19806 fixed completed-run replay divergence and cross-instance run
 * exclusivity, but explicitly did not address unpersisted-run replay: the
 * retained backlog has no notion of "this run never reached storage".
 *
 * THIS TEST FAILS ON MAIN BY DESIGN — it asserts the correct invariant, that a
 * run which persisted nothing must not replay to fresh subscribers. The
 * companion test (completed-run replay) passes, proving the harness is sound.
 *
 * Topology: the origin is a real Agent + Mastra bound to RedisStreamsPubSub A
 * (the module-singleton runtime); the non-origin is a directly instantiated
 * AgentThreadStreamRuntime bound to RedisStreamsPubSub B against the same
 * Redis — the per-instance sourceId is what distinguishes "processes", exactly
 * like test-fixtures/agent-thread-worker.entry.ts.
 *
 * Run: docker compose up -d --wait && pnpm vitest run src/unpersisted-run-phantom-replay.test.ts
 */
import { randomUUID } from 'node:crypto';
import { convertArrayToReadableStream, MockLanguageModelV2 } from '@internal/ai-sdk-v5/test';
import { Agent } from '@mastra/core/agent';
import { Mastra } from '@mastra/core/mastra';
import { MockMemory } from '@mastra/core/memory';
import { createClient } from 'redis';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

// Not part of the public surface; reach into core source exactly like
// test-fixtures/agent-thread-worker.entry.ts does.
import { AgentThreadStreamRuntime } from '../../../packages/core/src/agent/thread-stream-runtime';

import { flushRedis, REDIS_URL, waitFor } from '../test-fixtures/harness';
import { RedisStreamsPubSub } from './index';

type ThreadSubscription = Awaited<ReturnType<AgentThreadStreamRuntime['subscribeToThread']>>;

const AGENT_THREAD_KEY_SEPARATOR = '\u0000';

function threadStreamKeyFor(resourceId: string, threadId: string): string {
  const key = `${resourceId}${AGENT_THREAD_KEY_SEPARATOR}${threadId}`;
  return `mastra:topic:agent.thread-stream.${encodeURIComponent(key)}`;
}

const PHANTOM_DELTAS = ['Your refund', ' has been', ' approved.'];
const COMPLETED_DELTAS = ['All', ' good', ' here.'];

/** Emits a few text deltas, then fails the stream — error, not clean finish. */
function failingModel() {
  return new MockLanguageModelV2({
    doStream: async () => ({
      rawCall: { rawPrompt: null, rawSettings: {} },
      warnings: [],
      stream: convertArrayToReadableStream([
        { type: 'stream-start', warnings: [] },
        { type: 'response-metadata', id: 'id-0', modelId: 'mock-model-id', timestamp: new Date(0) },
        { type: 'text-start', id: 'text-1' },
        ...PHANTOM_DELTAS.map(delta => ({ type: 'text-delta' as const, id: 'text-1', delta })),
        { type: 'error' as const, error: new Error('model connection dropped mid-stream') },
      ]),
    }),
  });
}

function completingModel() {
  return new MockLanguageModelV2({
    doStream: async () => ({
      rawCall: { rawPrompt: null, rawSettings: {} },
      warnings: [],
      stream: convertArrayToReadableStream([
        { type: 'stream-start', warnings: [] },
        { type: 'response-metadata', id: 'id-1', modelId: 'mock-model-id', timestamp: new Date(0) },
        { type: 'text-start', id: 'text-1' },
        ...COMPLETED_DELTAS.map(delta => ({ type: 'text-delta' as const, id: 'text-1', delta })),
        { type: 'text-end', id: 'text-1' },
        { type: 'finish', finishReason: 'stop' as const, usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 } },
      ]),
    }),
  });
}

/**
 * Drain a subscription's stream until no part arrives for `quietMs`, then
 * unsubscribe. Replay from Redis arrives in one quick burst, so a short quiet
 * window collects the entire backlog served to a fresh subscriber.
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

const textOf = (parts: any[]) => parts.filter(p => p?.type === 'text-delta').map(p => p.payload?.text);
const shapeOf = (parts: any[]) => parts.map(p => p?.type);

describe.skipIf(!process.env.REDIS_URL && !process.env.CI && process.env.SKIP_REDIS_TESTS === '1')(
  'unpersisted runs must not replay as phantom messages on fresh subscribe (RedisStreamsPubSub)',
  () => {
    // Origin "process": a real Agent + Mastra on pubsub A (module-singleton runtime).
    // Non-origin "process": a second runtime instance (distinct sourceId) on pubsub B.
    const pubsubA = new RedisStreamsPubSub({ url: REDIS_URL });
    const pubsubB = new RedisStreamsPubSub({ url: REDIS_URL });
    const runtimeB = new AgentThreadStreamRuntime();

    let redis: ReturnType<typeof createClient>;

    beforeAll(async () => {
      // Fails fast (instead of hanging) when Redis isn't up.
      await flushRedis(REDIS_URL);
      redis = createClient({ url: REDIS_URL });
      await redis.connect();
    });

    afterAll(async () => {
      await redis?.quit().catch(() => {});
      await Promise.allSettled([pubsubA.close(), pubsubB.close()]);
      await flushRedis(REDIS_URL).catch(() => {});
    });

    /** All runtime events retained on the thread topic, oldest first. */
    async function topicEvents(streamKey: string): Promise<any[]> {
      const entries = await redis.xRange(streamKey, '-', '+');
      return entries.map(entry => JSON.parse((entry.message as Record<string, string>).event));
    }

    it('a run that failed mid-stream (and persisted nothing) does not replay to a fresh non-origin subscriber', async () => {
      const resourceId = `phantom-${Date.now()}`;
      const threadId = `thread-${randomUUID()}`;
      const streamKey = threadStreamKeyFor(resourceId, threadId);

      const memory = new MockMemory();
      await memory.createThread({ threadId, resourceId });
      const agent = new Agent({
        id: 'phantom-origin-agent',
        name: 'Phantom Origin Agent',
        instructions: 'Test agent',
        model: failingModel(),
        memory,
      });
      new Mastra({ agents: { phantomOriginAgent: agent }, logger: false, pubsub: pubsubA });

      // Origin runs a turn that fails mid-stream. consumeStream resolves even
      // though the run failed; output.error carries the model failure.
      const output = await agent.stream('please answer', {
        memory: { thread: threadId, resource: resourceId },
        modelSettings: { maxRetries: 0 },
      });
      const failedRunId = output.runId;
      await output.consumeStream();
      expect(output.error, 'fixture: the run must actually fail').toBeDefined();

      // Wait until the failed run is fully retained on the topic: its partial
      // deltas AND its terminal control event.
      await waitFor(async () => {
        const events = await topicEvents(streamKey);
        const parts = events.filter(e => e.type === 'stream-part' && e.runId === failedRunId).map(e => e.data.part);
        return (
          textOf(parts).length === PHANTOM_DELTAS.length &&
          events.some(e => e.type === 'run-completed' && e.runId === failedRunId)
        );
      }, 10_000);

      // Fixture guard 1: the partial content WAS published to the retained
      // topic — deltas plus an error part; the run terminated as an error,
      // not a clean stop.
      const publishedParts = (await topicEvents(streamKey))
        .filter(e => e.type === 'stream-part' && e.runId === failedRunId)
        .map(e => e.data.part);
      expect(textOf(publishedParts)).toEqual(PHANTOM_DELTAS);
      expect(shapeOf(publishedParts)).toContain('error');
      const finishPart = publishedParts.find(part => part?.type === 'finish');
      if (finishPart) expect(finishPart.payload?.stepResult?.reason).toBe('error');

      // Fixture guard 2: nothing from the failed run reached storage. The
      // broadcast parts carry the run's messageId — that id was never
      // persisted, so history can never reconcile the replayed content.
      const wireMessageId = publishedParts.find(part => part?.payload?.messageId)?.payload?.messageId;
      expect(wireMessageId, 'fixture: broadcast parts should carry the run messageId').toBeDefined();
      const recalled = await memory.recall({ threadId, resourceId });
      expect(recalled.messages.filter(message => message.id === wireMessageId)).toHaveLength(0);
      expect(recalled.messages.filter(message => message.role === 'assistant')).toHaveLength(0);

      // A client reconnects later and its fresh subscribe is served by a
      // non-origin runtime instance.
      const freshOnB = await runtimeB.subscribeToThread(
        agent as unknown as Parameters<AgentThreadStreamRuntime['subscribeToThread']>[0],
        { resourceId, threadId },
        pubsubB,
      );
      const backlogB = await collectBacklog(freshOnB);

      // Observe the origin's replay of the same backlog too (post-#19806 the
      // origin replays retained history as well — reported for the write-up).
      const freshOnA = await agent.subscribeToThread({ resourceId, threadId });
      const backlogA = await collectBacklog(freshOnA as ThreadSubscription);
      console.info(
        '[phantom-replay] non-origin backlog:',
        JSON.stringify(shapeOf(backlogB)),
        'text:',
        JSON.stringify(textOf(backlogB)),
      );
      console.info(
        '[phantom-replay] origin backlog:',
        JSON.stringify(shapeOf(backlogA)),
        'text:',
        JSON.stringify(textOf(backlogA)),
      );

      // THE INVARIANT (fails on main): a run that never persisted anything
      // must not replay to a fresh subscriber — there is no durable message
      // its replayed parts could ever be reconciled with.
      const phantomParts = backlogB.filter(part => part?.runId === failedRunId);
      expect(
        shapeOf(phantomParts),
        'stream-parts from the unpersisted failed run replayed to a fresh non-origin subscriber',
      ).toEqual([]);
    }, 60_000);

    it('companion: a completed (persisted) run replays to a fresh non-origin subscriber', async () => {
      const resourceId = `completed-${Date.now()}`;
      const threadId = `thread-${randomUUID()}`;
      const streamKey = threadStreamKeyFor(resourceId, threadId);

      const memory = new MockMemory();
      await memory.createThread({ threadId, resourceId });
      const agent = new Agent({
        id: 'completed-origin-agent',
        name: 'Completed Origin Agent',
        instructions: 'Test agent',
        model: completingModel(),
        memory,
      });
      new Mastra({ agents: { completedOriginAgent: agent }, logger: false, pubsub: pubsubA });

      const output = await agent.stream('please answer', {
        memory: { thread: threadId, resource: resourceId },
        modelSettings: { maxRetries: 0 },
      });
      const runId = output.runId;
      await output.consumeStream();
      expect(output.error).toBeUndefined();

      await waitFor(async () => {
        const events = await topicEvents(streamKey);
        return events.some(e => e.type === 'run-completed' && e.runId === runId);
      }, 10_000);

      // This run DID persist — which is exactly why its replay is legitimate,
      // and proves the failing test's "nothing persisted" fixture is meaningful.
      await waitFor(async () => {
        const recalled = await memory.recall({ threadId, resourceId });
        return recalled.messages.some(message => message.role === 'assistant');
      }, 10_000);

      const freshOnB = await runtimeB.subscribeToThread(
        agent as unknown as Parameters<AgentThreadStreamRuntime['subscribeToThread']>[0],
        { resourceId, threadId },
        pubsubB,
      );
      const backlogB = await collectBacklog(freshOnB);
      const replayedParts = backlogB.filter(part => part?.runId === runId);

      // What #19806 fixed, still working: completed runs replay in full.
      expect(textOf(replayedParts)).toEqual(COMPLETED_DELTAS);
      expect(shapeOf(replayedParts)).toContain('finish');
    }, 60_000);
  },
);
