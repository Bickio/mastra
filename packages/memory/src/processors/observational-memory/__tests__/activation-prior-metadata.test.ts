/**
 * Repro: the first observer pass after a buffered-chunk ACTIVATION loses the
 * "## Prior Thread Metadata" continuity section.
 *
 * Observational Memory carries ephemeral conversational state (current-task,
 * suggested-response) between observer passes via thread OM metadata:
 *
 *   1. Each full (sync) observer pass persists its <current-task> /
 *      <suggested-response> output into thread metadata
 *      (SyncObservationStrategy.persist → setThreadOMMetadata).
 *   2. The next pass reads it back and injects a "## Prior Thread Metadata"
 *      section into the observer prompt (sync.ts → observer.call
 *      → buildObserverTaskPrompt).
 *
 * Buffered (async) observer passes intentionally skip continuation hints
 * (AsyncBufferObservationStrategy passes skipContinuationHints: true, and the
 * prompt instructs the model "Output <observations> every time."), so buffered
 * chunks carry `currentTask: undefined` / `suggestedContinuation: undefined`.
 *
 * BUG: when those chunks are ACTIVATED, ObservationalMemory.activate()
 * unconditionally overwrites thread OM metadata with the last activated
 * chunk's (absent) hints:
 *
 *   // observational-memory.ts (activate)
 *   const newMetadata = setThreadOMMetadata(thread.metadata, {
 *     suggestedResponse: lastActivated.suggestedContinuation, // undefined
 *     currentTask: lastActivated.currentTask,                 // undefined
 *     threadTitle: chunkThreadTitle,                          // undefined
 *   });
 *
 * setThreadOMMetadata shallow-merges, so the explicit `undefined` values
 * clobber the previously persisted currentTask/suggestedResponse. The next
 * observer pass therefore receives NO "## Prior Thread Metadata" section and
 * must re-derive the conversational state from compressed observations alone
 * (in production this caused the observer to hallucinate "waiting for the
 * user to respond" while the agent had never replied).
 *
 * Note the asymmetry: reflect() preserves prior values when a pass yields
 * none (`metadataUpdate.currentTask ?? previousOmMetadata?.currentTask`),
 * but activate() has no such fallback.
 */
import { MockLanguageModelV2, convertArrayToReadableStream } from '@internal/ai-sdk-v5/test';
import type { MastraDBMessage, MastraMessageContentV2 } from '@mastra/core/agent';
import { getThreadOMMetadata } from '@mastra/core/memory';
import { InMemoryMemory, InMemoryDB } from '@mastra/core/storage';
import { describe, it, expect, beforeEach } from 'vitest';

import { ObservationalMemory } from '../observational-memory';

// =============================================================================
// Helpers
// =============================================================================

function createTestMessage(content: string, role: 'user' | 'assistant', id: string, createdAt: Date): MastraDBMessage {
  const messageContent: MastraMessageContentV2 = {
    format: 2,
    parts: [{ type: 'text', text: content }],
  };
  return { id, role, content: messageContent, type: 'text', createdAt };
}

/** ~50 tokens per message. `count` messages starting at `start`, 1s apart. */
function createBatch(label: string, count: number, start: Date): MastraDBMessage[] {
  return Array.from({ length: count }, (_, i) =>
    createTestMessage(
      `${label} ${i}: `.padEnd(200, 'x'),
      i % 2 === 0 ? 'user' : 'assistant',
      `${label}-${i}`,
      new Date(start.getTime() + i * 1000),
    ),
  );
}

const FULL_PASS_OUTPUT = `<observations>
- 🔴 User asked the agent to reconcile the Q3 invoice discrepancies [task]
- Agent pulled invoice data and found 3 mismatched line items; ledger cross-check still running
</observations>
<current-task>
- Primary: Reconcile Q3 invoice discrepancies (cross-check in progress — user has NOT been given any results yet)
</current-task>
<suggested-response>
Do not end the turn yet — finish the ledger cross-check and report the 3 mismatches to the user.
</suggested-response>`;

const BUFFERED_PASS_OUTPUT = `<observations>
- Agent continued the ledger cross-check across additional invoice lines
</observations>`;

/**
 * Marker appended to the observer task prompt when skipContinuationHints=true
 * (i.e. buffered/async passes). See buildObserverTaskPrompt in observer-agent.ts.
 */
const SKIP_HINTS_MARKER = 'Output <observations> every time.';

interface CapturedPass {
  kind: 'buffered' | 'full';
  prompt: string;
  hasPriorMetadata: boolean;
}

/**
 * Prompt-aware mock observer model.
 *
 * Captures the exact prompt of every observer pass, and behaves like a
 * compliant model: on buffered passes (whose prompt contains the
 * skip-continuation-hints instruction) it returns ONLY <observations>;
 * on full passes it also returns <current-task> and <suggested-response>.
 */
function createObserverModel(passes: CapturedPass[]) {
  return new MockLanguageModelV2({
    doGenerate: async () => {
      throw new Error('Unexpected doGenerate call — OM should use the stream path');
    },
    doStream: async options => {
      const prompt = options.prompt
        .map(msg =>
          typeof msg.content === 'string'
            ? msg.content
            : msg.content.map(part => (part.type === 'text' ? part.text : '')).join('\n'),
        )
        .join('\n');

      const isBufferedPass = prompt.includes(SKIP_HINTS_MARKER);
      passes.push({
        kind: isBufferedPass ? 'buffered' : 'full',
        prompt,
        hasPriorMetadata: prompt.includes('## Prior Thread Metadata'),
      });

      const text = isBufferedPass ? BUFFERED_PASS_OUTPUT : FULL_PASS_OUTPUT;
      return {
        stream: convertArrayToReadableStream([
          { type: 'stream-start', warnings: [] },
          { type: 'response-metadata', id: 'mock-response', modelId: 'mock-model', timestamp: new Date() },
          { type: 'text-start', id: 'text-1' },
          { type: 'text-delta', id: 'text-1', delta: text },
          { type: 'text-end', id: 'text-1' },
          { type: 'finish', finishReason: 'stop', usage: { inputTokens: 100, outputTokens: 50, totalTokens: 150 } },
        ]),
        rawCall: { rawPrompt: null, rawSettings: {} },
        warnings: [],
      };
    },
  });
}

// =============================================================================
// Test
// =============================================================================

describe('Prior Thread Metadata across buffered-chunk activation', () => {
  let storage: InMemoryMemory;
  let om: ObservationalMemory;
  let passes: CapturedPass[];
  const resourceId = 'test-resource';

  async function setup(threadId: string) {
    storage = new InMemoryMemory({ db: new InMemoryDB() });
    await storage.saveThread({
      thread: {
        id: threadId,
        resourceId,
        title: 'Test Thread',
        createdAt: new Date(),
        updatedAt: new Date(),
        metadata: {},
      },
    });

    passes = [];
    const model = createObserverModel(passes);
    om = new ObservationalMemory({
      storage,
      scope: 'thread',
      observation: {
        model,
        messageTokens: 600, // low threshold so sync observation triggers cheaply (prod: 30_000)
        bufferTokens: 300, //  async buffering enabled                         (prod:  6_000)
        bufferActivation: 0.8,
      },
      reflection: {
        model,
        observationTokens: 50_000, // high to keep reflection out of the picture
      },
    });
  }

  beforeEach(() => {
    passes = [];
  });

  it('control: carries Prior Thread Metadata between consecutive full observer passes', async () => {
    const threadId = 'thread-control';
    await setup(threadId);
    const t0 = new Date('2026-01-01T00:00:00Z');

    // Pass 1 — full observation; persists current-task/suggested-response to thread metadata
    const batch1 = createBatch('batch1', 18, t0);
    const res1 = await om.observe({ threadId, resourceId, messages: batch1 });
    expect(res1.observed).toBe(true);

    // Pass 2 — full observation over new messages
    const batch2 = createBatch('batch2', 18, new Date(t0.getTime() + 60_000));
    const res2 = await om.observe({ threadId, resourceId, messages: [...batch1, ...batch2] });
    expect(res2.observed).toBe(true);

    expect(passes).toHaveLength(2);
    // Pass 1 has no prior state yet; pass 2 must carry pass 1's state forward.
    expect(passes[1]!.prompt).toContain('## Prior Thread Metadata');
    expect(passes[1]!.prompt).toContain('- prior current-task:');
    expect(passes[1]!.prompt).toContain('- prior suggested-response:');
  });

  it('BUG: the first observer pass after activation receives NO Prior Thread Metadata', async () => {
    const threadId = 'thread-activation';
    await setup(threadId);
    const t0 = new Date('2026-01-01T00:00:00Z');

    // Pass 1 — full observation seeds thread metadata with current-task/suggested-response
    const batch1 = createBatch('seed', 18, t0);
    const res1 = await om.observe({ threadId, resourceId, messages: batch1 });
    expect(res1.observed).toBe(true);

    const metadataAfterPass1 = getThreadOMMetadata((await storage.getThreadById({ threadId }))?.metadata ?? {});
    expect(metadataAfterPass1?.currentTask).toContain('Reconcile Q3 invoice discrepancies');

    // Pass 2 — another full observation BEFORE activation: carry-forward works.
    const batch2 = createBatch('pre-activation', 18, new Date(t0.getTime() + 60_000));
    const res2 = await om.observe({ threadId, resourceId, messages: [...batch1, ...batch2] });
    expect(res2.observed).toBe(true);
    const preActivationPass = passes.at(-1)!;
    expect(preActivationPass.kind).toBe('full');
    expect(preActivationPass.prompt).toContain('## Prior Thread Metadata');
    expect(preActivationPass.prompt).toContain('- prior current-task:');

    // Pass 3 — buffered pass: async buffering (skipContinuationHints) creates a
    // chunk that, by design, carries no current-task/suggested-response hints.
    const batch3 = createBatch('buffered', 8, new Date(t0.getTime() + 120_000));
    const bufferRes = await om.buffer({ threadId, resourceId, messages: [...batch1, ...batch2, ...batch3] });
    expect(bufferRes.buffered).toBe(true);
    expect(passes.at(-1)!.kind).toBe('buffered');

    // ACTIVATION — buffered observations are applied, raw messages evicted.
    // Same call the agent loop makes mid-turn (ObservationStep.runThresholdObservation).
    const activation = await om.activate({ threadId, resourceId, messages: [...batch1, ...batch2, ...batch3] });
    expect(activation.activated).toBe(true);

    // Pass 4 — first full observation AFTER activation
    const batch4 = createBatch('post-activation', 18, new Date(t0.getTime() + 180_000));
    const res4 = await om.observe({
      threadId,
      resourceId,
      messages: [...batch1, ...batch2, ...batch3, ...batch4],
    });
    expect(res4.observed).toBe(true);

    const postActivationPass = passes.at(-1)!;
    expect(postActivationPass.kind).toBe('full');

    // Diagnostic trail: kind + prior-metadata presence for every observer pass

    console.info(
      'observer passes:',
      passes.map((p, i) => `#${i + 1} ${p.kind}: priorMetadata=${p.hasPriorMetadata}`).join('  |  '),
    );

    // ── THE BUG ────────────────────────────────────────────────────────────
    // The first observer pass after activation should still receive the last
    // known current-task/suggested-response as continuity hints. Instead,
    // activate() overwrote thread OM metadata with the activated chunk's
    // absent hints, so the section is missing entirely and the observer must
    // re-derive conversational state from compressed observations alone.
    expect(
      postActivationPass.prompt.includes('## Prior Thread Metadata'),
      `first observer pass after activation lost the "## Prior Thread Metadata" section.\n` +
        `Prompt received by the post-activation observer pass:\n\n${postActivationPass.prompt}`,
    ).toBe(true);

    // Root cause: activation wiped the persisted metadata.
    const metadataAfterActivation = getThreadOMMetadata((await storage.getThreadById({ threadId }))?.metadata ?? {});
    expect(metadataAfterActivation?.currentTask).toBeDefined();
    expect(metadataAfterActivation?.suggestedResponse).toBeDefined();
  });
});
