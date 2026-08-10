/**
 * Repro: the thread-stream runtime broadcasts every agent-loop stream part
 * VERBATIM to the pubsub topic `agent.thread-stream.<key>` — including the
 * parts that embed the ENTIRE raw model request:
 *
 *   - `step-start.payload.request` — the full HTTP request body sent to the
 *     provider (llm-execution-step.ts `onResult` → step-start payload). When
 *     the context contains base64 media (images, PDFs), the whole encoded
 *     document is in here.
 *   - `finish` / `step-finish` parts — `payload.metadata.request` repeats the
 *     request, `payload.output.steps[]` carries a DefaultStepResult per step
 *     that each repeats its own cumulative request AND the full response
 *     messages, and `payload.messages` repeats them again.
 *
 * `#withBroadcastStream`/`emitPart` (thread-stream-runtime.ts) publishes each
 * part as a `stream-part` event without stripping any of this, and also
 * retains every part in an in-memory parts[] array for subscriber replay.
 *
 * Consequence in production (with Redis-backed pubsub): a single thread's
 * stream reached 1.07 GB — individual finish parts of ~216 MB when the
 * context held base64 documents — and every subscribe replays the stream
 * from id 0, OOM-killing a 2 GiB server in a loop. The in-process
 * EventEmitterPubSub produces the same broadcast payloads, so this repro
 * needs no Redis: a ~1 MB marker standing in for base64 media multiplies
 * into a multi-MB finish event.
 *
 * The fix must sanitize only the BROADCAST copy (before parts.push +
 * publish); the run's own local output must keep exposing `request`
 * (public `output.request` contract) — that's the control test.
 */
import { MockLanguageModelV2, convertArrayToReadableStream } from '@internal/ai-sdk-v5/test';
import { describe, expect, it } from 'vitest';

import { EventEmitterPubSub } from '../../events/event-emitter';
import type { Event } from '../../events/types';
import { MockMemory } from '../../memory/mock';
import { InMemoryStore } from '../../storage/mock';
import { Agent } from '../agent';

const AGENT_THREAD_KEY_SEPARATOR = '\u0000';

// Short probe we can search for; the full marker is ~1 MiB standing in for
// base64 media (an attached document) echoed back in the provider request.
const MARKER_PROBE = 'BASE64_MEDIA_MARKER';
const MARKER = MARKER_PROBE + '_'.padEnd(1024 * 1024, 'x');

function createAgent(pubsub: EventEmitterPubSub) {
  const model = new MockLanguageModelV2({
    doStream: async () => ({
      // The provider's echo of the raw HTTP request body — the full prompt,
      // including any base64 media in context. Real providers (and the AI SDK
      // fetch layer) return exactly this shape.
      request: { body: JSON.stringify({ messages: [{ role: 'user', content: MARKER }] }) },
      warnings: [],
      rawCall: { rawPrompt: null, rawSettings: {} },
      stream: convertArrayToReadableStream([
        { type: 'stream-start', warnings: [] },
        { type: 'response-metadata', id: 'id-0', modelId: 'mock-model-id', timestamp: new Date(0) },
        { type: 'text-start', id: 'text-1' },
        { type: 'text-delta', id: 'text-1', delta: 'ok' },
        { type: 'text-end', id: 'text-1' },
        { type: 'finish', finishReason: 'stop', usage: { inputTokens: 10, outputTokens: 2, totalTokens: 12 } },
      ]),
    }),
  });

  return new Agent({
    id: 'broadcast-leak-agent',
    name: 'Broadcast Leak Agent',
    instructions: 'test agent',
    model,
    memory: new MockMemory({ storage: new InMemoryStore() }),
    pubsub,
  });
}

async function runWithBroadcastCapture(threadId: string) {
  const pubsub = new EventEmitterPubSub();
  const resourceId = 'user-1';
  const topic = `agent.thread-stream.${encodeURIComponent([resourceId, threadId].join(AGENT_THREAD_KEY_SEPARATOR))}`;

  const events: Event[] = [];
  await pubsub.subscribe(topic, async event => {
    events.push(event);
  });

  const agent = createAgent(pubsub);
  const output = await agent.stream('hello', {
    memory: { thread: { id: threadId }, resource: resourceId },
  });
  await output.consumeStream();

  // The broadcast pump publishes each part before waking local readers, but
  // the terminal `run-completed` lands via _waitUntilFinished — wait for it
  // so the capture is complete.
  const deadline = Date.now() + 10_000;
  while (!events.some(e => (e.data as { type?: string } | undefined)?.type === 'run-completed')) {
    if (Date.now() > deadline) throw new Error('timed out waiting for run-completed broadcast');
    await new Promise(resolve => setTimeout(resolve, 10));
  }

  return { output, events };
}

function streamParts(events: Event[]) {
  return events
    .map(e => e.data as { type?: string; part?: { type?: string; payload?: any } } | undefined)
    .filter(data => data?.type === 'stream-part')
    .map(data => data!.part!);
}

describe('thread-stream broadcast embeds the full model request (repro)', () => {
  it('control: the local run output still exposes request (public output.request contract)', async () => {
    const { output } = await runWithBroadcastCapture('control-thread');

    // The fix must NOT break this: callers of agent.stream() keep access to
    // the raw request via the output's own delayed promise.
    const request = await output.request;
    expect(JSON.stringify(request)).toContain(MARKER_PROBE);
  });

  it('bug: broadcast stream-parts must not embed the raw model request', async () => {
    const { events } = await runWithBroadcastCapture('bug-thread');
    const parts = streamParts(events);

    // Quantify the amplification for the issue writeup: with a ~1 MB request
    // echo, the marker is repeated in step-start.payload.request,
    // finish.payload.metadata.request, finish.payload.output.steps[].request
    // and finish.payload.messages — the largest single broadcast event
    // serializes to multiple MB.
    const leaking = parts
      .map(part => ({ partType: part.type, serializedBytes: JSON.stringify(part).length }))
      .filter((_, i) => JSON.stringify(parts[i]).includes(MARKER_PROBE));
    const largestEventBytes = Math.max(...events.map(e => JSON.stringify(e).length));
    const totalBroadcastBytes = events.reduce((sum, e) => sum + JSON.stringify(e).length, 0);

    expect(
      leaking,
      `broadcast stream-part events embed the raw model request (marker = ${MARKER.length} bytes standing in for base64 media). ` +
        `Leaking parts: ${JSON.stringify(leaking)}. ` +
        `Largest single broadcast event: ${largestEventBytes} bytes; ` +
        `total broadcast volume for one 2-word run: ${totalBroadcastBytes} bytes.`,
    ).toEqual([]);

    const stepStart = parts.find(part => part.type === 'step-start');
    expect(stepStart).toBeDefined();
    expect(stepStart!.payload ?? {}).not.toHaveProperty('request');

    for (const type of ['step-finish', 'finish'] as const) {
      const part = parts.find(p => p.type === type);
      expect(part, `expected a broadcast ${type} part`).toBeDefined();
      expect(part!.payload?.metadata ?? {}, `${type}.payload.metadata.request`).not.toHaveProperty('request');
      expect(part!.payload?.output ?? {}, `${type}.payload.output.steps`).not.toHaveProperty('steps');
      expect(part!.payload ?? {}, `${type}.payload.messages`).not.toHaveProperty('messages');
    }
  });
});
